use super::{error, ProcessGroup, Store};
use crate::{Device, Result};
use std::time::Duration;

/// Row-major Cartesian topology over every rank in a process group.
/// Each process holds the axis groups containing its own rank.
#[derive(Debug, Clone)]
pub struct DeviceMesh {
    world: ProcessGroup,
    shape: Vec<usize>,
    coordinate: Vec<usize>,
    axes: Vec<ProcessGroup>,
}

impl DeviceMesh {
    /// Constructs all local axis groups in axis order. Every rank must use
    /// the same shape and a shared namespace unique to this mesh.
    pub fn new(
        world: ProcessGroup,
        store: &Store,
        shape: &[usize],
        namespace: &str,
        timeout: Duration,
    ) -> Result<Self> {
        let size = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
        if shape.is_empty() || size != Some(world.size() as usize) || namespace.is_empty() {
            return Err(error("mesh shape must cover the world and namespace must be nonempty"));
        }
        let coordinate = coordinate(shape, world.rank() as usize);
        let mut axes = Vec::with_capacity(shape.len());
        if shape.len() == 1 {
            axes.push(world.clone());
        } else {
            for (axis, &size) in shape.iter().enumerate() {
                let suffix = coordinate
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != axis)
                    .map(|(_, value)| value.to_string())
                    .collect::<Vec<_>>()
                    .join(".");
                let store = store.with_prefix(&format!("{namespace}/axis{axis}/{suffix}"))?;
                let rank = coordinate[axis] as i32;
                let group = match world.device() {
                    Device::Cpu => ProcessGroup::gloo(&store, rank, size as i32, None, timeout)?,
                    Device::Cuda(device) => {
                        ProcessGroup::nccl(&store, rank, size as i32, device, timeout)?
                    }
                    _ => return Err(error("unsupported mesh device")),
                };
                axes.push(group);
            }
        }
        Ok(Self { world, shape: shape.to_vec(), coordinate, axes })
    }

    pub fn world(&self) -> &ProcessGroup {
        &self.world
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn coordinate(&self) -> &[usize] {
        &self.coordinate
    }
    pub fn axis_group(&self, axis: usize) -> Option<&ProcessGroup> {
        self.axes.get(axis)
    }

    pub fn coordinate_of(&self, rank: i32) -> Result<Vec<usize>> {
        if !(0..self.world.size()).contains(&rank) {
            return Err(error("rank is outside the mesh"));
        }
        Ok(coordinate(&self.shape, rank as usize))
    }
}

fn coordinate(shape: &[usize], mut rank: usize) -> Vec<usize> {
    let mut output = vec![0; shape.len()];
    for (&size, index) in shape.iter().zip(output.iter_mut()).rev() {
        *index = rank % size;
        rank /= size;
    }
    output
}
