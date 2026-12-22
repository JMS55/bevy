
fn decompress_vertex_position(compressed_position: vec4<f32>, aabb_center: vec3<f32>, aabb_half_extents: vec3<f32>) -> vec3<f32> {
    return aabb_center + aabb_half_extents * compressed_position.xyz;
}

fn decompress_vertex_normal(compressed_normal: vec2<f32>) -> vec3<f32> {
    return octahedral_decode_signed(compressed_normal);
}

fn decompress_vertex_tangent(compressed_tangent: vec2<f32>) -> vec4<f32> {
    return octahedral_decode_tangent(compressed_tangent);
}

// Matches bevy_mesh::vertex::encode_tangent_angle. The normal must
// already be decoded. The sign of the angle is the tangent handedness.
fn decode_tangent_angle(turn: f32, n: vec3<f32>) -> vec4<f32> {
    let hemisphere = select(1.0, -1.0, n.z < -1e-6);
    let a = -1.0 / (hemisphere + n.z);
    let axis = vec3(n.x * n.y * a, hemisphere + n.y * n.y * a, -n.y);
    let angle = abs(turn) * 6.283185307179586;
    return vec4(axis * cos(angle) + cross(n, axis) * sin(angle), sign(turn));
}

fn decompress_vertex_uv(compressed_uv: vec2<f32>, uv_min_and_extents: vec4<f32>) -> vec2<f32> {
    return uv_min_and_extents.xy + uv_min_and_extents.zw * compressed_uv;
}

/// For decoding normals or unit direction vectors from octahedral coordinates. Input is [-1, 1].
fn octahedral_decode_signed(v: vec2<f32>) -> vec3<f32> {
    var n = vec3(v.xy, 1.0 - abs(v.x) - abs(v.y));
    let t = saturate(-n.z);
    let w = select(vec2(t), vec2(-t), n.xy >= vec2(0.0));
    n = vec3(n.xy + w, n.z);
    return normalize(n);
}

/// Decode tangent vectors from octahedral coordinates and return the sign. Input is [-1, 1]. The y component should have been mapped to always be positive and then encoded the sign.
fn octahedral_decode_tangent(v: vec2<f32>) -> vec4<f32> {
    let sign = sign(v.y);
    var f = v;
    f.y = abs(f.y);
    f.y = f.y * 2.0 - 1.0;
    return vec4<f32>(octahedral_decode_signed(f), sign);
}

/// https://jcgt.org/published/0003/02/01/paper.pdf
/// For encoding normals or unit direction vectors as octahedral coordinates.
fn octahedral_encode(v: vec3<f32>) -> vec2<f32> {
    var n = v / (abs(v.x) + abs(v.y) + abs(v.z));
    let octahedral_wrap = (1.0 - abs(n.yx)) * select(vec2(-1.0), vec2(1.0), n.xy >= vec2f(0.0));
    let n_xy = select(octahedral_wrap, n.xy, n.z >= 0.0);
    return n_xy * 0.5 + 0.5;
}

/// For decoding normals or unit direction vectors from octahedral coordinates.
fn octahedral_decode(v: vec2<f32>) -> vec3<f32> {
    let f = v * 2.0 - 1.0;
    return octahedral_decode_signed(f);
}
