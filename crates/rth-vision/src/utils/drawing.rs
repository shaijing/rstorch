//! Raster drawing on CHW images.

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};
use font8x8::{UnicodeFonts, BASIC_FONTS};
use image::{Rgb, RgbImage};
use rth::{Device, Kind, Result, Tensor};

use crate::transforms::functional::to_dtype;

use super::invalid;

#[derive(Clone, Copy, Debug, Default)]
pub enum Palette<'a> {
    /// Deterministically assigns a distinct color to each instance.
    #[default]
    Automatic,
    Color([u8; 3]),
    Colors(&'a [[u8; 3]]),
}

impl Palette<'_> {
    fn colors(self, count: usize) -> Result<Vec<[u8; 3]>> {
        match self {
            Self::Automatic => Ok((0..count)
                .map(|i| {
                    let i = (i % 255) as u32;
                    [(1u32 << 25) - 1, (1u32 << 15) - 1, (1u32 << 21) - 1]
                        .map(|base| ((base % 255 * i) % 255) as u8)
                })
                .collect()),
            Self::Color(rgb) => Ok(vec![rgb; count]),
            Self::Colors(colors) if colors.len() >= count => Ok(colors[..count].to_vec()),
            Self::Colors(_) => Err(invalid("provide at least one color per instance")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum LabelFont<'a> {
    /// Portable fallback with 8×8 basic Latin glyphs.
    Bitmap { scale: u8 },
    /// Bytes of a TrueType or OpenType font and its size in pixels.
    TrueType { bytes: &'a [u8], size: f32 },
}

impl Default for LabelFont<'_> {
    fn default() -> Self {
        Self::Bitmap { scale: 1 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BoundingBoxOptions<'a> {
    pub colors: Palette<'a>,
    pub width: u32,
    pub fill: bool,
    pub labels: Option<&'a [&'a str]>,
    pub font: LabelFont<'a>,
    pub label_colors: Option<Palette<'a>>,
    pub label_background: Option<Palette<'a>>,
}

impl Default for BoundingBoxOptions<'_> {
    fn default() -> Self {
        Self {
            colors: Palette::Automatic,
            width: 1,
            fill: false,
            labels: None,
            font: LabelFont::default(),
            label_colors: None,
            label_background: None,
        }
    }
}

/// Draws XYXY boxes or quadrilaterals represented by four XY point pairs.
/// Returns the original dtype and device. Grayscale images become RGB when a
/// box is drawn.
pub fn draw_bounding_boxes(
    image: &Tensor,
    boxes: &Tensor,
    options: BoundingBoxOptions<'_>,
) -> Result<Tensor> {
    let _guard = rth::no_grad_guard();
    let kind = image_kind(image, true)?;
    let size = boxes.size();
    let [count, coords @ (4 | 8)] = size.as_slice() else {
        return Err(invalid("boxes must have shape [N, 4] or [N, 8]"));
    };
    let count = *count as usize;
    if let Some(labels) = options.labels {
        if labels.len() != count {
            return Err(invalid("provide one label per box"));
        }
    }
    if count == 0 {
        return Ok(image.shallow_clone());
    }
    if options.width == 0 {
        return Err(invalid("box outline width must be positive"));
    }
    let colors = options.colors.colors(count)?;
    let label_colors = options.label_colors.map(|palette| palette.colors(count)).transpose()?;
    let background_colors =
        options.label_background.map(|palette| palette.colors(count)).transpose()?;
    let coordinates = coordinates(boxes)?;
    let mut canvas = Canvas::from_tensor(image, kind)?;
    let font = options.labels.map(|_| TextPainter::new(options.font)).transpose()?;
    for (i, points) in coordinates.chunks_exact(*coords as usize).enumerate() {
        let color = colors[i];
        if *coords == 4 {
            let [x1, y1, x2, y2] = <[f64; 4]>::try_from(points).unwrap();
            if x1 > x2 || y1 > y2 {
                return Err(invalid("XYXY boxes must have ordered coordinates"));
            }
            canvas.rectangle([x1, y1, x2, y2].map(pixel), color, options.width, options.fill);
        } else {
            let corners = [
                [points[0], points[1]],
                [points[2], points[3]],
                [points[4], points[5]],
                [points[6], points[7]],
            ]
            .map(|point| point.map(pixel));
            canvas.quadrilateral(&corners, color, options.width, options.fill);
        }
        if let (Some(labels), Some(font)) = (options.labels, &font) {
            let margin = f64::from(options.width) + 1.0;
            let label_color = label_colors.as_ref().map(|colors| colors[i]).unwrap_or_else(|| {
                if background_colors.is_some() {
                    [0; 3]
                } else {
                    color
                }
            });
            font.draw(
                &mut canvas,
                [pixel(points[0]) + margin, pixel(points[1]) + margin],
                labels[i],
                label_color,
                background_colors.as_ref().map(|colors| colors[i]),
            );
        }
    }
    canvas.to_tensor(image, kind)
}

/// Overlays boolean masks of shape `[H, W]` or `[N, H, W]` on an RGB image.
/// At overlapping pixels the overlay color is black, matching torchvision.
pub fn draw_segmentation_masks(
    image: &Tensor,
    masks: &Tensor,
    alpha: f64,
    palette: Palette<'_>,
) -> Result<Tensor> {
    let _guard = rth::no_grad_guard();
    let kind = image_kind(image, false)?;
    let (_, h, w) = image.size3()?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(invalid("mask alpha must be in [0, 1]"));
    }
    let masks = if masks.dim() == 2 { masks.f_unsqueeze(0)? } else { masks.shallow_clone() };
    let (n, mh, mw) = masks.size3()?;
    if masks.f_kind()? != Kind::Bool || [mh, mw] != [h, w] {
        return Err(invalid("expected boolean masks with the same height and width as the image"));
    }
    if n == 0 || alpha == 0.0 {
        return Ok(image.shallow_clone());
    }
    let masks = masks.f_to_device(image.device())?;
    let colors = palette.colors(n as usize)?;
    let mut overlay = image.shallow_clone();
    for (i, rgb) in colors.into_iter().enumerate() {
        let color = if kind == Kind::Uint8 {
            Tensor::f_from_slice(&rgb)?
        } else {
            Tensor::f_from_slice(&rgb.map(|c| f64::from(c) / 255.0))?.f_to_kind(kind)?
        };
        let color = color.f_to_device(image.device())?.f_view([3, 1, 1])?;
        overlay = color.f_where_self(&masks.f_get(i as i64)?, &overlay)?;
    }
    let overlap = masks.f_sum_dim_intlist([0i64].as_slice(), false, Kind::Int64)?.f_gt(1)?;
    overlay = overlay.f_masked_fill(&overlap, 0)?;
    image.f_mul_scalar(1.0 - alpha)?.f_add(&overlay.f_mul_scalar(alpha)?)?.f_to_kind(kind)
}

#[derive(Clone, Copy, Debug)]
pub struct KeypointOptions<'a> {
    pub connectivity: &'a [(usize, usize)],
    pub color: [u8; 3],
    pub line_color: [u8; 3],
    pub radius: u32,
    pub width: u32,
    pub visibility: Option<&'a Tensor>,
}

impl Default for KeypointOptions<'_> {
    fn default() -> Self {
        Self {
            connectivity: &[],
            color: [255; 3],
            line_color: [255; 3],
            radius: 2,
            width: 3,
            visibility: None,
        }
    }
}

/// Draws visible points and connections for keypoints of shape `[N, K, 2]`.
pub fn draw_keypoints(
    image: &Tensor,
    keypoints: &Tensor,
    options: KeypointOptions<'_>,
) -> Result<Tensor> {
    let _guard = rth::no_grad_guard();
    let kind = image_kind(image, false)?;
    let (n, k, xy) = keypoints.size3()?;
    if xy != 2
        || options.width == 0
        || options.connectivity.iter().any(|&(i, j)| i >= k as usize || j >= k as usize)
    {
        return Err(invalid("invalid keypoint shape, connection index or line width"));
    }
    let visibility = match options.visibility {
        Some(values) => {
            let shape = values.size();
            if shape != [n, k] && shape != [n, k, 1] {
                return Err(invalid("keypoint visibility must have shape [N, K] or [N, K, 1]"));
            }
            Some(Vec::<bool>::try_from(
                values.f_to_device(Device::Cpu)?.f_to_kind(Kind::Bool)?.f_reshape([-1])?,
            )?)
        }
        None => None,
    };
    if n == 0 || k == 0 {
        return Ok(image.shallow_clone());
    }
    let mut canvas = Canvas::from_tensor(image, kind)?;
    let values = coordinates(keypoints)?;
    let visible =
        |inst, point| visibility.as_ref().is_none_or(|flags| flags[inst * k as usize + point]);
    for (instance, points) in values.chunks_exact(k as usize * 2).enumerate() {
        let coord = |i: usize| [pixel(points[i * 2]), pixel(points[i * 2 + 1])];
        for i in 0..k as usize {
            if visible(instance, i) {
                canvas.dot(coord(i), options.radius, options.color);
            }
        }
        for &(a, b) in options.connectivity {
            if visible(instance, a) && visible(instance, b) {
                canvas.line(coord(a), coord(b), options.width, options.line_color);
            }
        }
    }
    canvas.to_tensor(image, kind)
}

fn image_kind(image: &Tensor, grayscale: bool) -> Result<Kind> {
    let (c, h, w) = image.size3()?;
    if h <= 0 || w <= 0 || (c != 3 && !(grayscale && c == 1)) {
        return Err(invalid("expected a nonempty RGB image, or grayscale for bounding boxes"));
    }
    let kind = image.f_kind()?;
    if kind != Kind::Uint8 && !image.f_is_floating_point()? {
        return Err(invalid("image must have uint8 or floating-point samples"));
    }
    Ok(kind)
}

fn coordinates(input: &Tensor) -> Result<Vec<f64>> {
    let input = input.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?;
    let values: Vec<f64> = input.try_into()?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("drawing coordinates must be finite"));
    }
    Ok(values)
}

fn pixel(value: f64) -> f64 {
    // Cast saturates at i32 limits, bounding subsequent stroke arithmetic.
    f64::from(value as i32)
}

struct Canvas {
    pixels: RgbImage,
}

impl Canvas {
    fn from_tensor(input: &Tensor, kind: Kind) -> Result<Self> {
        let (c, h, w) = input.size3()?;
        let width = u32::try_from(w).map_err(|_| invalid("image width exceeds u32"))?;
        let height = u32::try_from(h).map_err(|_| invalid("image height exceeds u32"))?;
        let pixels = input.f_to_device(Device::Cpu)?;
        let pixels = if c == 1 { pixels.f_expand([3, h, w], false)? } else { pixels };
        let pixels = if kind == Kind::Uint8 {
            pixels
        } else {
            let pixels =
                if kind == Kind::Double { pixels } else { pixels.f_to_kind(Kind::Float)? };
            to_dtype(&pixels, Kind::Uint8, true)?
        };
        let pixels = pixels.f_permute([1, 2, 0])?.f_contiguous()?;
        let mut bytes = vec![0; pixels.numel()];
        let len = bytes.len();
        pixels.f_copy_data_u8(&mut bytes, len)?;
        Ok(Self {
            pixels: RgbImage::from_raw(width, height, bytes)
                .ok_or_else(|| invalid("invalid RGB buffer"))?,
        })
    }

    fn to_tensor(self, input: &Tensor, kind: Kind) -> Result<Tensor> {
        let (width, height) = self.pixels.dimensions();
        let result = Tensor::f_from_slice(self.pixels.as_raw())?
            .f_view([i64::from(height), i64::from(width), 3])?
            .f_permute([2, 0, 1])?;
        to_dtype(&result, kind, true)?.f_to_device(input.device())
    }

    fn blend(&mut self, x: i64, y: i64, color: [u8; 3], alpha: u8) {
        if x < 0
            || y < 0
            || x >= i64::from(self.pixels.width())
            || y >= i64::from(self.pixels.height())
        {
            return;
        }
        let pixel = self.pixels.get_pixel_mut(x as u32, y as u32);
        if alpha == 255 {
            *pixel = Rgb(color);
        } else {
            let alpha = u32::from(alpha);
            for channel in 0..3 {
                let old = u32::from(pixel[channel]);
                let new = u32::from(color[channel]);
                pixel[channel] = ((old * (255 - alpha) + new * alpha + 127) / 255) as u8;
            }
        }
    }

    fn region(&mut self, [x1, y1, x2, y2]: [f64; 4], mut plot: impl FnMut(&mut Self, i64, i64)) {
        let x1 = (x1.floor() as i64).max(0);
        let y1 = (y1.floor() as i64).max(0);
        let x2 = (x2.ceil() as i64).min(i64::from(self.pixels.width()) - 1);
        let y2 = (y2.ceil() as i64).min(i64::from(self.pixels.height()) - 1);
        for y in y1..=y2 {
            for x in x1..=x2 {
                plot(self, x, y);
            }
        }
    }

    fn rectangle(&mut self, bounds: [f64; 4], color: [u8; 3], width: u32, fill: bool) {
        self.region(bounds, |canvas, x, y| {
            let [x1, y1, x2, y2] = bounds;
            let border = [(x as f64 - x1), (x2 - x as f64), (y as f64 - y1), (y2 - y as f64)]
                .into_iter()
                .any(|distance| distance < f64::from(width));
            if border || fill {
                canvas.blend(x, y, color, if border { 255 } else { 100 });
            }
        });
    }

    fn quadrilateral(&mut self, vertices: &[[f64; 2]; 4], color: [u8; 3], width: u32, fill: bool) {
        // The dashed first edge indicates the orientation of the rectangle.
        self.dashed_line(vertices[0], vertices[1], width, color);
        for i in 1..4 {
            self.line(vertices[i], vertices[(i + 1) % 4], width, color);
        }
        if !fill {
            return;
        }
        let first = vertices[0];
        let bounds = vertices.iter().fold([first[0], first[1], first[0], first[1]], |acc, p| {
            [acc[0].min(p[0]), acc[1].min(p[1]), acc[2].max(p[0]), acc[3].max(p[1])]
        });
        self.region(bounds, |canvas, x, y| {
            let (mut positive, mut negative) = (false, false);
            for i in 0..4 {
                let [ax, ay] = vertices[i];
                let [bx, by] = vertices[(i + 1) % 4];
                let cross = (bx - ax) * (y as f64 - ay) - (by - ay) * (x as f64 - ax);
                positive |= cross > 0.0;
                negative |= cross < 0.0;
            }
            if !(positive && negative) {
                canvas.blend(x, y, color, 100);
            }
        });
    }

    fn dashed_line(&mut self, start: [f64; 2], end: [f64; 2], width: u32, color: [u8; 3]) {
        let [sx, sy] = start;
        let [dx, dy] = [end[0] - sx, end[1] - sy];
        let length = dx.hypot(dy);
        if length == 0.0 {
            return;
        }
        // Find the visible portion first so far-off-canvas coordinates do not
        // cause unbounded dash iteration. Keep phase relative to the real start.
        let margin = f64::from(width);
        let limit = [
            f64::from(self.pixels.width()) + 2.0 * margin,
            f64::from(self.pixels.height()) + 2.0 * margin,
        ];
        let Some((first, last)) =
            clip_line(start.map(|v| v + margin), end.map(|v| v + margin), limit)
        else {
            return;
        };
        let distance = |[x, y]: [f64; 2]| (x - sx - margin).hypot(y - sy - margin);
        let step = 10.0;
        let mut dash = (distance(first) / step).floor() * step;
        let end_at = distance(last).min(length);
        let point = |at: f64| [pixel(sx + dx * at / length), pixel(sy + dy * at / length)];
        while dash <= end_at {
            self.line(point(dash), point((dash + 5.0).min(length)), width, color);
            dash += step;
        }
    }

    fn dot(&mut self, [x, y]: [f64; 2], radius: u32, color: [u8; 3]) {
        if radius == 0 {
            return;
        }
        let radius = f64::from(radius);
        if radius > f64::from(self.pixels.width()) + f64::from(self.pixels.height()) + 64.0 {
            // Bounding region fallback for unusually large point sizes.
            self.region([x - radius, y - radius, x + radius, y + radius], |canvas, a, b| {
                if (a as f64 - x).powi(2) + (b as f64 - y).powi(2) <= radius * radius {
                    canvas.blend(a, b, color, 255);
                }
            });
            return;
        }
        let mut span = |row: i64, half: i64| {
            let y = y + row as f64;
            self.region([x - half as f64, y, x + half as f64, y], |canvas, x, y| {
                canvas.blend(x, y, color, 255);
            });
        };
        let (mut dx, mut dy) = (radius as i64, 0);
        let mut error = 1 - dx;
        while dx >= dy {
            span(dy, dx);
            span(-dy, dx);
            span(dx, dy);
            span(-dx, dy);
            dy += 1;
            if error < 0 {
                error += 2 * dy + 1;
            } else {
                dx -= 1;
                error += 2 * (dy - dx) + 1;
            }
        }
    }

    fn line(&mut self, start: [f64; 2], end: [f64; 2], width: u32, color: [u8; 3]) {
        let [sx, sy] = start;
        let [ex, ey] = end;
        if width == 1 {
            let extent =
                [f64::from(self.pixels.width()) - 1.0, f64::from(self.pixels.height()) - 1.0];
            if let Some(([sx, sy], [ex, ey])) = clip_line(start, end, extent) {
                let (mut x, mut y, ex, ey) =
                    (sx.round() as i64, sy.round() as i64, ex.round() as i64, ey.round() as i64);
                let (dx, dy) = ((ex - x).abs(), -(ey - y).abs());
                let (step_x, step_y) = ((ex - x).signum(), (ey - y).signum());
                let mut error = dx + dy;
                loop {
                    self.blend(x, y, color, 255);
                    if (x, y) == (ex, ey) {
                        break;
                    }
                    let doubled = 2 * error;
                    if doubled >= dy {
                        error += dy;
                        x += step_x;
                    }
                    if doubled <= dx {
                        error += dx;
                        y += step_y;
                    }
                }
            }
        } else {
            let (dx, dy) = (ex - sx, ey - sy);
            let length = dx.hypot(dy);
            if length == 0.0 {
                self.blend(sx as i64, sy as i64, color, 255);
                return;
            }
            let radius = f64::from(width) / 2.0;
            self.region(
                [
                    sx.min(ex) - radius,
                    sy.min(ey) - radius,
                    sx.max(ex) + radius,
                    sy.max(ey) + radius,
                ],
                |canvas, x, y| {
                    let (vx, vy) = (x as f64 - sx, y as f64 - sy);
                    let along = (vx * dx + vy * dy) / length;
                    let across = (dx * vy - dy * vx) / length;
                    if (0.0..=length).contains(&along) && (-radius..radius).contains(&across) {
                        canvas.blend(x, y, color, 255);
                    }
                },
            );
        }
    }
}

type Line = ([f64; 2], [f64; 2]);

fn clip_line(start: [f64; 2], end: [f64; 2], limit: [f64; 2]) -> Option<Line> {
    let delta = [end[0] - start[0], end[1] - start[1]];
    let (mut first, mut last) = (0.0f64, 1.0f64);
    for axis in 0..2 {
        if delta[axis] == 0.0 {
            if !(0.0..=limit[axis]).contains(&start[axis]) {
                return None;
            }
        } else {
            let a = -start[axis] / delta[axis];
            let b = (limit[axis] - start[axis]) / delta[axis];
            first = first.max(a.min(b));
            last = last.min(a.max(b));
        }
    }
    (first <= last).then(|| {
        let point = |t| [start[0] + delta[0] * t, start[1] + delta[1] * t];
        (point(first), point(last))
    })
}

enum TextPainter<'a> {
    Bitmap(u8),
    Vector(FontRef<'a>, PxScale),
}

impl<'a> TextPainter<'a> {
    fn new(font: LabelFont<'a>) -> Result<Self> {
        match font {
            LabelFont::Bitmap { scale } if scale > 0 => Ok(Self::Bitmap(scale)),
            LabelFont::Bitmap { .. } => Err(invalid("bitmap font scale must be positive")),
            LabelFont::TrueType { bytes, size } if size.is_finite() && size > 0.0 => {
                Ok(Self::Vector(
                    FontRef::try_from_slice(bytes).map_err(|error| invalid(error.to_string()))?,
                    PxScale::from(size),
                ))
            }
            LabelFont::TrueType { .. } => Err(invalid("font size must be positive and finite")),
        }
    }

    fn draw(
        &self,
        canvas: &mut Canvas,
        [left, top]: [f64; 2],
        text: &str,
        color: [u8; 3],
        background: Option<[u8; 3]>,
    ) {
        match self {
            Self::Bitmap(scale) => {
                let scale = i64::from(*scale);
                let (left, top) = (left as i64, top as i64);
                let width = 8i64.saturating_mul(scale).saturating_mul(text.chars().count() as i64);
                if let Some(background) = background {
                    canvas.region(
                        [
                            left as f64 - 1.0,
                            top as f64 - 1.0,
                            left as f64 + width as f64,
                            (top + 8 * scale) as f64,
                        ],
                        |canvas, x, y| canvas.blend(x, y, background, 255),
                    );
                }
                for (index, ch) in text.chars().enumerate() {
                    let Some(bits) = BASIC_FONTS.get(ch).or_else(|| BASIC_FONTS.get('?')) else {
                        continue;
                    };
                    let x0 = left.saturating_add(index as i64 * 8 * scale);
                    if x0 >= i64::from(canvas.pixels.width()) {
                        break;
                    }
                    for (y, bits) in bits.into_iter().enumerate() {
                        for x in 0..8 {
                            if bits & (1 << x) == 0 {
                                continue;
                            }
                            let px = x0 + x * scale;
                            let py = top + y as i64 * scale;
                            canvas.region(
                                [
                                    px as f64,
                                    py as f64,
                                    (px + scale - 1) as f64,
                                    (py + scale - 1) as f64,
                                ],
                                |canvas, x, y| canvas.blend(x, y, color, 255),
                            );
                        }
                    }
                }
            }
            Self::Vector(font, scale) => {
                let metadata = font.as_scaled(*scale);
                let mut pen = left as f32;
                let baseline = top as f32 + metadata.ascent();
                let mut previous = None;
                let mut glyphs = Vec::new();
                for ch in text.chars() {
                    let glyph = metadata.glyph_id(ch);
                    if let Some(previous) = previous {
                        pen += metadata.kern(previous, glyph);
                    }
                    if let Some(outline) = font
                        .outline_glyph(glyph.with_scale_and_position(*scale, point(pen, baseline)))
                    {
                        glyphs.push(outline);
                    }
                    pen += metadata.h_advance(glyph);
                    previous = Some(glyph);
                }
                if let Some(background) = background {
                    let bottom = f64::from(baseline - metadata.descent());
                    canvas.region(
                        [left - 1.0, top - 1.0, f64::from(pen) + 1.0, bottom + 1.0],
                        |canvas, x, y| canvas.blend(x, y, background, 255),
                    );
                }
                for glyph in glyphs {
                    let bounds = glyph.px_bounds();
                    glyph.draw(|x, y, coverage| {
                        canvas.blend(
                            bounds.min.x as i64 + i64::from(x),
                            bounds.min.y as i64 + i64::from(y),
                            color,
                            (coverage * 255.0).round() as u8,
                        )
                    });
                }
            }
        }
    }
}
