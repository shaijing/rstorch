use super::{DeviceMesh, ProcessGroup, ReduceOp, error};
use crate::{
    Result, Tensor,
    autograd::{self, AutogradFunction, BackwardContext, ForwardContext},
    nn::SyncBatchNormCollective,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Replicate,
    Shard(usize),
    PartialSum,
}

/// A local tensor with a logical shape and one placement per mesh axis.
/// Materialization and redistribution support first-order autograd. All ranks
/// must participate in the corresponding backward passes.
pub struct DTensor {
    mesh: DeviceMesh,
    shape: Vec<i64>,
    placements: Vec<Placement>,
    local: Tensor,
}

impl DTensor {
    pub fn from_local(
        local: Tensor,
        mesh: DeviceMesh,
        shape: &[i64],
        placements: &[Placement],
    ) -> Result<Self> {
        validate(&mesh, shape, placements)?;
        if !local.defined()
            || local.device() != mesh.world().device()
            || local.size() != bounds(shape, mesh.shape(), mesh.coordinate(), placements).1
        {
            return Err(error("DTensor local shape or device does not match the placement"));
        }
        Ok(Self { mesh, shape: shape.to_vec(), placements: placements.to_vec(), local })
    }

    /// Slices an identically initialized full tensor on every rank.
    /// PartialSum placements require supplying explicit local contributions.
    pub fn distribute(full: &Tensor, mesh: DeviceMesh, placements: &[Placement]) -> Result<Self> {
        let shape = full.size();
        validate(&mesh, &shape, placements)?;
        if placements.contains(&Placement::PartialSum) {
            return Err(error("use from_local for PartialSum placements"));
        }
        let (offset, size) = bounds(&shape, mesh.shape(), mesh.coordinate(), placements);
        let local = view(full.shallow_clone(), &offset, &size)?.f_clone_with_memory_format(None)?;
        Self::from_local(local, mesh, &shape, placements)
    }

    pub fn local(&self) -> &Tensor {
        &self.local
    }
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Materializes the global tensor on every rank.
    pub fn full_tensor(&self) -> Result<Tensor> {
        let mut local = self.local.shallow_clone();
        let mut placements = self.placements.clone();
        for axis in (0..placements.len()).rev() {
            let group = self.mesh.axis_group(axis).unwrap();
            let dim = match placements[axis] {
                Placement::Replicate => continue,
                Placement::PartialSum => {
                    local = group.sum(&local)?;
                    placements[axis] = Placement::Replicate;
                    continue;
                }
                Placement::Shard(dim) => dim,
            };
            let mut coord = self.mesh.coordinate().to_vec();
            let lengths: Vec<_> = (0..group.size())
                .map(|rank| {
                    coord[axis] = rank as usize;
                    bounds(&self.shape, self.mesh.shape(), &coord, &placements).1[dim]
                })
                .collect();
            let width = lengths.iter().copied().max().unwrap();
            if width != 0 {
                let gather = Gather { group: group.clone(), dim, width, lengths };
                local = if local.requires_grad() {
                    autograd::apply(gather, &[&local])?.remove(0)
                } else {
                    gather.forward_tensor(&local)?
                };
            }
            placements[axis] = Placement::Replicate;
        }
        Ok(local)
    }

    pub fn redistribute(&self, placements: &[Placement]) -> Result<Self> {
        if placements == self.placements {
            return Self::from_local(
                self.local.shallow_clone(),
                self.mesh.clone(),
                &self.shape,
                placements,
            );
        }
        validate(&self.mesh, &self.shape, placements)?;
        if placements.contains(&Placement::PartialSum) {
            return Err(error("redistribution to PartialSum requires explicit contributions"));
        }
        Self::distribute(&self.full_tensor()?, self.mesh.clone(), placements)
    }

    /// Adds tensors of equal shape and placement on the same mesh.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.same_layout(rhs)?;
        Self::from_local(
            self.local.f_add(&rhs.local)?,
            self.mesh.clone(),
            &self.shape,
            &self.placements,
        )
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.same_layout(rhs)?;
        if self.placements.contains(&Placement::PartialSum) {
            return Err(error("resolve PartialSum before multiplication"));
        }
        Self::from_local(
            self.local.f_mul(&rhs.local)?,
            self.mesh.clone(),
            &self.shape,
            &self.placements,
        )
    }

    /// Local matrix multiplication with placement propagation. A contraction
    /// sharded on both operands yields a PartialSum along that mesh axis.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if !self.same_mesh(rhs)
            || self.shape.len() != 2
            || rhs.shape.len() != 2
            || self.shape[1] != rhs.shape[0]
        {
            return Err(error("DTensor matmul expects compatible matrices on the same mesh"));
        }
        let placements = self
            .placements
            .iter()
            .zip(&rhs.placements)
            .map(|(left, right)| match (left, right) {
                (Placement::Replicate, Placement::Replicate) => Ok(Placement::Replicate),
                (Placement::Shard(0), Placement::Replicate) => Ok(Placement::Shard(0)),
                (Placement::Replicate, Placement::Shard(1)) => Ok(Placement::Shard(1)),
                (Placement::Shard(1), Placement::Shard(0)) => Ok(Placement::PartialSum),
                _ => Err(error("redistribute unsupported DTensor matmul placements first")),
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_local(
            self.local.f_matmul(&rhs.local)?,
            self.mesh.clone(),
            &[self.shape[0], rhs.shape[1]],
            &placements,
        )
    }

    fn same_mesh(&self, rhs: &Self) -> bool {
        self.mesh.world().same_group(rhs.mesh.world()) && self.mesh.shape() == rhs.mesh.shape()
    }

    fn same_layout(&self, rhs: &Self) -> Result<()> {
        if self.shape != rhs.shape || self.placements != rhs.placements || !self.same_mesh(rhs) {
            return Err(error("DTensor operands must have the same mesh, shape and placements"));
        }
        Ok(())
    }
}

struct Gather {
    group: ProcessGroup,
    dim: usize,
    width: i64,
    lengths: Vec<i64>,
}

impl Gather {
    fn pad(&self, input: &Tensor) -> Result<Tensor> {
        let mut shape = input.size();
        shape[self.dim] = self.width - shape[self.dim];
        if shape[self.dim] == 0 {
            return Ok(input.shallow_clone());
        }
        let zeros = Tensor::f_zeros(shape, (input.kind(), input.device()))?;
        Tensor::f_cat(&[input, &zeros], self.dim as i64)
    }

    fn forward_tensor(&self, input: &Tensor) -> Result<Tensor> {
        let dim = self.dim as i64;
        let pieces = self
            .group
            .all_gather(&self.pad(input)?)?
            .into_iter()
            .zip(&self.lengths)
            .map(|(chunk, &len)| chunk.f_narrow(dim, 0, len))
            .collect::<Result<Vec<_>>>()?;
        Tensor::f_cat(&pieces, dim)
    }
}

impl AutogradFunction for Gather {
    type State = ();

    fn forward(&self, _ctx: &mut ForwardContext, inputs: &[Tensor]) -> Result<(Vec<Tensor>, ())> {
        Ok((vec![self.forward_tensor(&inputs[0])?], ()))
    }

    fn backward(
        &self,
        _ctx: &BackwardContext<'_>,
        _state: &(),
        grads: &[Tensor],
    ) -> Result<Vec<Option<Tensor>>> {
        let mut offset = 0;
        let chunks = self
            .lengths
            .iter()
            .map(|&len| {
                let chunk = grads[0].f_narrow(self.dim as i64, offset, len)?;
                offset += len;
                self.pad(&chunk)
            })
            .collect::<Result<Vec<_>>>()?;
        let grad = self.group.reduce_scatter(&chunks, ReduceOp::Sum)?;
        Ok(vec![Some(grad.f_narrow(
            self.dim as i64,
            0,
            self.lengths[self.group.rank() as usize],
        )?)])
    }
}

fn validate(mesh: &DeviceMesh, shape: &[i64], placements: &[Placement]) -> Result<()> {
    if shape.iter().any(|&size| size < 0)
        || placements.len() != mesh.shape().len()
        || placements.iter().any(|p| matches!(p, Placement::Shard(dim) if *dim >= shape.len()))
    {
        return Err(error("invalid DTensor logical shape or placements"));
    }
    Ok(())
}

fn view(mut tensor: Tensor, start: &[i64], lengths: &[i64]) -> Result<Tensor> {
    for (dim, (&start, &len)) in start.iter().zip(lengths).enumerate() {
        tensor = tensor.f_narrow(dim as i64, start, len)?;
    }
    Ok(tensor)
}

fn bounds(
    shape: &[i64],
    mesh: &[usize],
    coordinate: &[usize],
    placements: &[Placement],
) -> (Vec<i64>, Vec<i64>) {
    let mut start = vec![0; shape.len()];
    let mut lengths = shape.to_vec();
    for ((&parts, &rank), placement) in mesh.iter().zip(coordinate).zip(placements) {
        if let Placement::Shard(dim) = *placement {
            let (offset, length) = chunk_bounds(lengths[dim], parts, rank);
            start[dim] += offset;
            lengths[dim] = length;
        }
    }
    (start, lengths)
}

pub(super) fn chunk_bounds(size: i64, parts: usize, rank: usize) -> (i64, i64) {
    let width = chunk_width(size, parts);
    let start = width.saturating_mul(rank as i64).min(size);
    (start, width.min(size - start))
}

pub(super) fn chunk_width(size: i64, parts: usize) -> i64 {
    let parts = parts as i64;
    size / parts + i64::from(size % parts != 0)
}
