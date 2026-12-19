use alloc::collections::VecDeque;
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_math::Vec3A;
use bevy_mesh::{Mesh, MeshAttributeCompressionFlags, MeshRaytracingFlags, VertexAttributeValues};
use bevy_platform::collections::HashMap;
use bevy_render::{
    diagnostic::{DiagnosticsRecorder, RecordDiagnostics},
    mesh::{
        allocator::{MeshAllocator, MeshBufferSlice},
        RenderMesh,
    },
    render_asset::ExtractedAssets,
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
};

/// After compacting this many vertices worth of meshes per frame, no further BLAS will be compacted.
/// Lower this number to distribute the work across more frames.
const MAX_COMPACTION_VERTICES_PER_FRAME: u32 = 400_000;

/// Under the `wgpu_hal` build path, we need to manage BLAS lifetimes ourselves.
/// Since solari keeps both current and previous frame TLAS's around, only after
/// two TLAS builds since we marked it for deletion is it safe to delete a BLAS.
const TLAS_BUILDS_BEFORE_DELETION_ALLOWED: usize = 2;

#[derive(Resource, Default)]
pub struct BlasManager {
    blas: HashMap<AssetId<Mesh>, MeshBlas>,
    compaction_queue: VecDeque<(BlasKey, u32, bool)>,
    changed: Vec<AssetId<Mesh>>,
    /// BLAS that are pending deletion, one batch per TLAS build. The back batch collects
    /// retirements since the last build, and every batch ahead of it has one more build to wait
    /// out.
    pending_deletions: VecDeque<Vec<Blas>>,
}

impl BlasManager {
    pub fn get(&self, key: &BlasKey) -> Option<&Blas> {
        self.blas.get(&key.mesh)?.get(key.opacity)
    }

    pub fn device_address(&self, key: &BlasKey) -> Option<u64> {
        self.get(key)?.handle()
    }

    /// If a mesh is raytracing compatible, but its [`Mesh::raytracing`] flags don't declare
    /// the required opacity.
    pub fn is_undeclared(&self, key: &BlasKey) -> bool {
        self.blas
            .get(&key.mesh)
            .is_some_and(|mesh| !mesh.requires.contains(key.opacity.flag()))
    }

    pub(super) fn layout(&self, mesh: AssetId<Mesh>) -> VertexLayout {
        self.blas[&mesh].layout
    }

    pub fn changed_meshes(&self) -> &[AssetId<Mesh>] {
        &self.changed
    }

    pub fn note_tlas_build(&mut self) {
        if !self.pending_deletions.is_empty() {
            self.pending_deletions.push_back(Vec::new());
        }
    }

    fn insert(&mut self, key: BlasKey, blas: Blas) {
        let slot = self.blas.entry(key.mesh).or_default().slot_mut(key.opacity);
        if let Some(old) = slot.replace(blas) {
            self.retire(old);
        }

        self.changed.push(key.mesh);
    }

    fn remove_mesh(&mut self, mesh: AssetId<Mesh>) {
        self.changed.push(mesh);
        self.compaction_queue.retain(|(key, ..)| key.mesh != mesh);

        if let Some(removed) = self.blas.remove(&mesh) {
            for blas in removed.into_iter() {
                self.retire(blas);
            }
        }
    }

    fn retire(&mut self, blas: Blas) {
        match self.pending_deletions.back_mut() {
            Some(batch) => batch.push(blas),
            None => self.pending_deletions.push_back(vec![blas]),
        }
    }
}

struct MeshBlas {
    layout: VertexLayout,
    requires: MeshRaytracingFlags,
    opaque: Option<Blas>,
    non_opaque: Option<Blas>,
}

impl Default for MeshBlas {
    fn default() -> Self {
        Self {
            layout: VertexLayout::default(),
            requires: MeshRaytracingFlags::empty(),
            opaque: None,
            non_opaque: None,
        }
    }
}

impl MeshBlas {
    fn get(&self, opacity: BlasOpacity) -> Option<&Blas> {
        match opacity {
            BlasOpacity::Opaque => self.opaque.as_ref(),
            BlasOpacity::NonOpaque => self.non_opaque.as_ref(),
        }
    }

    fn slot_mut(&mut self, opacity: BlasOpacity) -> &mut Option<Blas> {
        match opacity {
            BlasOpacity::Opaque => &mut self.opaque,
            BlasOpacity::NonOpaque => &mut self.non_opaque,
        }
    }

    fn into_iter(self) -> impl Iterator<Item = Blas> {
        self.opaque.into_iter().chain(self.non_opaque)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlasKey {
    pub mesh: AssetId<Mesh>,
    pub opacity: BlasOpacity,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlasOpacity {
    Opaque,
    NonOpaque,
}

impl BlasOpacity {
    fn declared(flags: MeshRaytracingFlags) -> impl Iterator<Item = Self> {
        [Self::Opaque, Self::NonOpaque]
            .into_iter()
            .filter(move |opacity: &BlasOpacity| flags.contains(opacity.flag()))
    }

    pub fn flag(self) -> MeshRaytracingFlags {
        match self {
            Self::Opaque => MeshRaytracingFlags::OPAQUE,
            Self::NonOpaque => MeshRaytracingFlags::NON_OPAQUE,
        }
    }

    fn geometry_flags(self) -> AccelerationStructureGeometryFlags {
        match self {
            Self::Opaque => AccelerationStructureGeometryFlags::OPAQUE,
            Self::NonOpaque => AccelerationStructureGeometryFlags::empty(),
        }
    }
}

pub fn prepare_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut diagnostics: Option<ResMut<DiagnosticsRecorder>>,
) {
    blas_manager.changed.clear();

    // Delete BLAS for deleted or modified meshes
    for asset_id in extracted_meshes
        .removed
        .iter()
        .chain(extracted_meshes.modified.iter())
    {
        blas_manager.remove_mesh(*asset_id);
    }

    if extracted_meshes.extracted.is_empty() {
        return;
    }

    let mut blas_resources = Vec::new();
    for (asset_id, mesh) in &extracted_meshes.extracted {
        let Some(layout) = VertexLayout::from_mesh(mesh) else {
            continue;
        };
        let state = blas_manager.blas.entry(*asset_id).or_default();
        state.requires = mesh.raytracing;
        state.layout = layout;
        if mesh.raytracing.is_empty() {
            continue;
        }
        let vertex_slice = mesh_allocator.mesh_vertex_slice(asset_id).unwrap();
        let index_slice = mesh_allocator.mesh_index_slice(asset_id).unwrap();
        let index_format = IndexFormat::from(mesh.indices().unwrap());
        let positions = BuildPositions::new(mesh, layout, &vertex_slice, &render_device);

        for opacity in BlasOpacity::declared(mesh.raytracing) {
            let key = BlasKey {
                mesh: *asset_id,
                opacity,
            };
            let (blas, blas_size) =
                allocate_blas(&positions, &index_slice, index_format, key, &render_device);
            blas_manager.insert(key, blas);
            blas_manager
                .compaction_queue
                .push_back((key, blas_size.vertex_count, false));
            blas_resources.push((
                key,
                positions.clone(),
                index_slice.buffer,
                index_slice.range.start,
                blas_size,
            ));
        }
    }

    // Build geometry into each BLAS
    let build_entries = blas_resources
        .iter()
        .map(|(key, positions, index_buffer, first_index, blas_size)| {
            let geometry = BlasTriangleGeometry {
                size: blas_size,
                vertex_buffer: &positions.buffer,
                first_vertex: positions.first,
                vertex_stride: positions.stride,
                index_buffer: Some(index_buffer),
                first_index: Some(*first_index),
                transform_buffer: positions.transform.as_deref(),
                transform_buffer_offset: positions.transform.as_ref().map(|_| 0),
            };
            BlasBuildEntry {
                blas: blas_manager.get(key).unwrap(),
                geometry: BlasGeometries::TriangleGeometries(vec![geometry]),
            }
        })
        .collect::<Vec<_>>();

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("blas_build_command_encoder"),
    });
    let time_span = diagnostics
        .as_mut()
        .map(|diagnostics| diagnostics.time_span(&mut command_encoder, "blas_build"));
    command_encoder.build_acceleration_structures(&build_entries, &[]);
    if let Some(time_span) = time_span {
        time_span.end(&mut command_encoder);
    }
    render_queue.submit([command_encoder.finish()]);
}

pub fn compact_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    let queue_size = blas_manager.compaction_queue.len();
    let mut meshes_processed = 0;
    let mut vertices_compacted = 0;

    while !blas_manager.compaction_queue.is_empty()
        && vertices_compacted < MAX_COMPACTION_VERTICES_PER_FRAME
        && meshes_processed < queue_size
    {
        meshes_processed += 1;

        let (key, vertex_count, compaction_started) =
            blas_manager.compaction_queue.pop_front().unwrap();

        let Some(blas) = blas_manager.get(&key) else {
            continue;
        };

        if !compaction_started {
            blas.prepare_compaction_async(|_| {});
        }

        if blas.ready_for_compaction() {
            let compacted_blas = render_queue.compact_blas(blas);
            blas_manager.insert(key, compacted_blas);

            vertices_compacted += vertex_count;
            continue;
        }

        // BLAS not ready for compaction, put back in queue
        blas_manager
            .compaction_queue
            .push_back((key, vertex_count, true));
    }
}

pub fn delete_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    if blas_manager.pending_deletions.len() <= TLAS_BUILDS_BEFORE_DELETION_ALLOWED {
        return;
    }

    if let Some(deletable) = blas_manager
        .pending_deletions
        .pop_front()
        .filter(|b| !b.is_empty())
    {
        render_queue.on_submitted_work_done(move || drop(deletable));
    }
}

fn allocate_blas(
    positions: &BuildPositions,
    index_slice: &MeshBufferSlice,
    index_format: IndexFormat,
    key: BlasKey,
    render_device: &RenderDevice,
) -> (Blas, BlasTriangleGeometrySizeDescriptor) {
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: positions.format,
        vertex_count: positions.count,
        index_format: Some(index_format),
        index_count: Some(index_slice.range.len() as u32),
        flags: key.opacity.geometry_flags(),
    };

    // TODO: If we ever introduce BLAS refits, we need to be aware of the TLAS double-buffer
    // to avoid invalidating the previous frame TLAS
    let mut flags = AccelerationStructureFlags::PREFER_FAST_TRACE
        | AccelerationStructureFlags::ALLOW_COMPACTION;
    flags.set(
        AccelerationStructureFlags::USE_TRANSFORM,
        positions.transform.is_some(),
    );
    let blas = render_device.wgpu_device().create_blas(
        &CreateBlasDescriptor {
            label: Some(&format!("{} {:?}", key.mesh, key.opacity)),
            flags,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );

    (blas, blas_size)
}

/// Tail of InstanceGeometryIds in bindings.wesl. The low four bits select
/// packed position, normal, UV and tangent. Bit 4 means the tangent is
/// stored in position.w. The upper bits hold the word stride.
#[derive(Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(super) struct VertexLayout {
    descriptor: u32,
    uv_min: [f32; 2],
    center: [f32; 3],
    uv_width: f32,
    half_extents: [f32; 3],
    uv_height: f32,
}

impl VertexLayout {
    fn from_mesh(mesh: &Mesh) -> Option<Self> {
        if mesh.primitive_topology() != PrimitiveTopology::TriangleList || mesh.indices().is_none()
        {
            return None;
        }
        let mut attrs = mesh.attributes();
        let mut layout = Self::default();
        let angle = mesh
            .attribute_compression()
            .contains(MeshAttributeCompressionFlags::PACKED_TANGENT_ANGLE);
        for (flag, expected, packed) in [
            (1, Mesh::ATTRIBUTE_POSITION, VertexFormat::Snorm16x4),
            (2, Mesh::ATTRIBUTE_NORMAL, VertexFormat::Snorm16x2),
            (4, Mesh::ATTRIBUTE_UV_0, VertexFormat::Unorm16x2),
            (8, Mesh::ATTRIBUTE_TANGENT, VertexFormat::Snorm16x2),
        ] {
            if angle && expected.id == Mesh::ATTRIBUTE_TANGENT.id {
                if layout.descriptor & 3 != 3 {
                    return None;
                }
                layout.descriptor |= 16;
                continue;
            }
            let (attr, _) = attrs.next()?;
            if attr.id != expected.id {
                return None;
            }
            if attr.format == packed {
                layout.descriptor |= flag;
            } else if attr.format != expected.format {
                return None;
            }
        }
        if attrs.next().is_some() {
            return None;
        }
        layout.descriptor |= (mesh.get_vertex_size() as u32 / 4) << 5;
        if layout.descriptor & 1 != 0 {
            let bounds = mesh.final_aabb?;
            layout.center = ((bounds.min + bounds.max) * 0.5).to_array();
            layout.half_extents = ((bounds.max - bounds.min) * 0.5).to_array();
        }
        if layout.descriptor & 4 != 0 {
            let uv = mesh.final_uv_ranges[0]?;
            layout.uv_min = uv.min.to_array();
            [layout.uv_width, layout.uv_height] = (uv.max - uv.min).to_array();
        }
        Some(layout)
    }
}

#[derive(Clone)]
struct BuildPositions {
    buffer: Buffer,
    first: u32,
    count: u32,
    stride: u64,
    format: VertexFormat,
    transform: Option<Buffer>,
}

impl BuildPositions {
    fn new(
        mesh: &Mesh,
        layout: VertexLayout,
        slice: &MeshBufferSlice,
        device: &RenderDevice,
    ) -> Self {
        let mut input = Self {
            buffer: slice.buffer.clone(),
            first: slice.range.start,
            count: slice.range.len() as u32,
            stride: mesh.get_vertex_size(),
            format: VertexFormat::Float32x3,
            transform: None,
        };
        let Some(VertexAttributeValues::Snorm16x4(values)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return input;
        };
        let c = Vec3A::from_array(layout.center);
        let h = Vec3A::from_array(layout.half_extents);
        // Apply the same scale and bias as the vertex shader during construction.
        // BLAS transforms must be invertible, including for flat meshes.
        if device
            .features()
            .contains(WgpuFeatures::EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS)
            && h.min_element() > 0.0
        {
            input.format = VertexFormat::Snorm16x4;
            input.transform = Some(device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("solari_blas_decode_transform"),
                contents: bytemuck::cast_slice(&[
                    h.x, 0., 0., c.x, 0., h.y, 0., c.y, 0., 0., h.z, c.z,
                ]),
                usage: BufferUsages::BLAS_INPUT,
            }));
        } else {
            // Only the build needs a temporary float position stream. Ray hits
            // continue to fetch the original compressed vertex slab.
            let positions: Vec<_> = values
                .iter()
                .map(|&[x, y, z, _]| {
                    let v = Vec3A::new(x as f32, y as f32, z as f32);
                    (c + h * (v / 32767.0).max(Vec3A::NEG_ONE)).to_array()
                })
                .collect();
            input.buffer = device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("solari_blas_decoded_positions"),
                contents: bytemuck::cast_slice(&positions),
                usage: BufferUsages::BLAS_INPUT,
            });
            input.first = 0;
            input.stride = 12;
        }
        input
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_mesh::{Indices, MeshCompressionArgs};

    fn triangle() -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, Default::default())
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![[-3., 0., 2.], [5., 4., 2.], [1., 1., 8.]],
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[-1., 2.], [3., 2.], [1., 5.]])
            .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1., 0., 0., -1.]; 3])
            .with_inserted_indices(Indices::U32(vec![0, 1, 2]))
    }

    #[test]
    fn ray_vertex_layout_matches_interleaved_words() {
        for flags in 0..16 {
            let mut mesh = triangle();
            if flags & 1 != 0 {
                mesh.compress_positions().unwrap();
            }
            if flags & 2 != 0 {
                mesh.compress_normals().unwrap();
            }
            if flags & 4 != 0 {
                mesh.compress_uv0().unwrap();
            }
            if flags & 8 != 0 {
                mesh.compress_tangents().unwrap();
            }
            let layout = VertexLayout::from_mesh(&mesh).unwrap();
            assert_eq!(layout.descriptor & 15, flags);
            let stride = (layout.descriptor >> 5) as usize * 4;
            assert_eq!(stride * 3, mesh.create_packed_vertex_buffer_data().len());
            if flags & 1 != 0 {
                assert_eq!(layout.center, [1., 2., 5.]);
                assert_eq!(layout.half_extents, [4., 2., 3.]);
            }
            if flags & 4 != 0 {
                assert_eq!(layout.uv_min, [-1., 2.]);
                assert_eq!([layout.uv_width, layout.uv_height], [4., 3.]);
            }
        }
    }

    #[test]
    fn ray_vertex_layout_accepts_tangent_in_position() {
        let mut mesh = triangle();
        let mut args = MeshCompressionArgs::regular();
        args.compress_attributes |= MeshAttributeCompressionFlags::PACKED_TANGENT_ANGLE;
        mesh.compress_mesh(&args).unwrap();
        assert!(!mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT));
        assert_eq!(
            VertexLayout::from_mesh(&mesh).unwrap().descriptor,
            (4 << 5) | 23
        );
        let mut missing = triangle();
        missing.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
        assert!(VertexLayout::from_mesh(&missing).is_none());
    }

    #[test]
    fn ray_vertex_layout_requires_decode_bounds() {
        let mut mesh = triangle();
        mesh.compress_mesh(&MeshCompressionArgs::regular()).unwrap();
        assert_eq!(
            VertexLayout::from_mesh(&mesh).unwrap().descriptor,
            (5 << 5) | 15
        );
        let bounds = mesh.final_aabb.take();
        assert!(VertexLayout::from_mesh(&mesh).is_none());
        mesh.final_aabb = bounds;
        mesh.final_uv_ranges[0] = None;
        assert!(VertexLayout::from_mesh(&mesh).is_none());
    }
}
