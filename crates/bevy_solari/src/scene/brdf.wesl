import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::pbr_lighting::{D_GGX, V_SmithGGXCorrelated, specular_multiscatter};
import bevy_pbr::render::pbr_functions::calculate_F0_dielectric;
import bevy_pbr::render::utils::{rand_f, sample_cosine_hemisphere};
import bevy_render::maths::{PI, orthonormalize, pow5};
import package::scene::sampling::{sample_ggx_vndf, ggx_vndf_pdf, ggx_vndf_sample_invalid};
import package::scene::bindings::{ResolvedMaterial, MIRROR_ROUGHNESS_THRESHOLD, brdf_dfg_lut, brdf_dfg_lut_sampler};

enable wgpu_ray_query;

struct EvaluateAndSampleBrdfResult {
    wi: vec3<f32>,
    throughput: vec3<f32>,
    pdf: f32,
    diffuse_selected: bool,
}

struct LobeReflectances {
    specular: vec3<f32>,
    diffuse: vec3<f32>,
}

/// Hemispherical reflectance of each lobe
fn lobe_reflectances(F0_metal: vec3<f32>, F0_dielectric: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>) -> LobeReflectances {
    let multiscattering_factor = 1.0 / (F_ab.x + F_ab.y) - 1.0;
    let rho_specular_metallic = (F0_metal * F_ab.x + F_ab.y) * (1.0 + F0_metal * multiscattering_factor);
    let rho_specular_dielectric = (F0_dielectric * F_ab.x + F_ab.y) * (1.0 + F0_dielectric * multiscattering_factor);
    return LobeReflectances(
        mix(rho_specular_dielectric, rho_specular_metallic, material.metallic),
        (1.0 - material.metallic) * (1.0 - rho_specular_dielectric) * material.base_color,
    );
}

fn specular_lobe_sampling_probability(rho: LobeReflectances, perceptual_roughness: f32) -> f32 {
    let specular_luminance = luminance(rho.specular);
    let total_luminance = specular_luminance + luminance(rho.diffuse);
    let energy_probability = specular_luminance / max(total_luminance, 0.0001);

    // Give smooth dielectric reflections more specular samples to prevent undersampling
    let roughness_biased_probability = mix(0.5, energy_probability, perceptual_roughness);
    return max(energy_probability, roughness_biased_probability);
}

fn evaluate_and_sample_brdf(
    wo: vec3<f32>,
    world_normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    let NdotV = dot(world_normal, wo);
    if NdotV < 0.0001 { return EvaluateAndSampleBrdfResult(vec3(0.0), vec3(0.0), 0.0, false); }
    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3(material.reflectance));
    let rho = lobe_reflectances(F0_metal, F0_dielectric, material, F_ab);
    let specular_weight = specular_lobe_sampling_probability(rho, material.perceptual_roughness);
    let diffuse_weight = 1.0 - specular_weight;

    let TBN = orthonormalize(world_normal);
    let T = TBN[0];
    let B = TBN[1];
    let N = TBN[2];

    let wo_tangent = vec3(dot(wo, T), dot(wo, B), dot(wo, N));

    var wi: vec3<f32>;
    var wi_tangent: vec3<f32>;
    let diffuse_selected = rand_f(rng) < diffuse_weight;
    if diffuse_selected {
        wi = sample_cosine_hemisphere(world_normal, rng);
        wi_tangent = vec3(dot(wi, T), dot(wi, B), dot(wi, N));
    } else {
        wi_tangent = sample_ggx_vndf(wo_tangent, material.roughness, rng);
        if ggx_vndf_sample_invalid(wi_tangent) {
            return EvaluateAndSampleBrdfResult(vec3(0.0), vec3(0.0), 0.0, false);
        }
        wi = wi_tangent.x * T + wi_tangent.y * B + wi_tangent.z * N;

        // Mirror specular is a delta function
        if material.roughness <= MIRROR_ROUGHNESS_THRESHOLD {
            return EvaluateAndSampleBrdfResult(
                wi,
                evaluate_specular_brdf(wo, wi, world_normal, material, F_ab) / specular_weight,
                bitcast<f32>(0x7F800000u), // INF
                false,
            );
        }
    }

    let diffuse_pdf = wi_tangent.z / PI;
    let specular_pdf = ggx_vndf_pdf(wo_tangent, wi_tangent, material.roughness);
    let pdf = (diffuse_weight * diffuse_pdf) + (specular_weight * specular_pdf);
    let throughput = evaluate_brdf(wo, wi, world_normal, material, F_ab) / pdf;
    return EvaluateAndSampleBrdfResult(wi, throughput, pdf, diffuse_selected);
}

fn evaluate_brdf(
    wo: vec3<f32>,
    wi: vec3<f32>,
    world_normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
) -> vec3<f32> {
    return evaluate_diffuse_brdf(wo, wi, world_normal, material, F_ab) + evaluate_specular_brdf(wo, wi, world_normal, material, F_ab);
}

/// The parts of `evaluate_brdf` that only depend on the shading point, for evaluating the BRDF
/// for many light directions (e.g. RIS over light candidates). `evaluate_brdf_with_context` gives
/// the same result as `evaluate_brdf`, except that it skips the mirror specular delta lobe, which
/// light sampling can't hit.
struct BrdfEvalContext {
    wo: vec3<f32>,
    world_normal: vec3<f32>,
    NdotV: f32,
    /// rho.diffuse / PI
    diffuse: vec3<f32>,
    /// mix(F_dielectric * c_dielectric, F_metal * c_metal, metallic) = specular_a + specular_b * pow5(1 - LdotH),
    /// where c is the multiscattering energy compensation
    specular_a: vec3<f32>,
    specular_b: vec3<f32>,
    roughness: f32,
    a2: f32,
    /// The NdotV-only factor of lambdaV in V_SmithGGXCorrelated
    lambda_v_sqrt: f32,
    /// False for mirrors, whose specular lobe is a delta that light sampling can't hit
    specular_enabled: bool,
}

fn brdf_eval_context(wo: vec3<f32>, world_normal: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>) -> BrdfEvalContext {
    let NdotV = dot(world_normal, wo);
    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3(material.reflectance));
    let rho = lobe_reflectances(F0_metal, F0_dielectric, material, F_ab);
    let multiscattering_factor = 1.0 / (F_ab.x + F_ab.y) - 1.0;
    let c_metal = 1.0 + F0_metal * multiscattering_factor;
    let c_dielectric = 1.0 + F0_dielectric * multiscattering_factor;
    let specular_a = mix(c_dielectric * F0_dielectric, c_metal * F0_metal, material.metallic);
    let specular_b = mix(c_dielectric * (1.0 - F0_dielectric), c_metal * (1.0 - F0_metal), material.metallic);
    let a2 = material.roughness * material.roughness;
    return BrdfEvalContext(
        wo,
        world_normal,
        NdotV,
        rho.diffuse / PI,
        specular_a,
        specular_b,
        material.roughness,
        a2,
        sqrt((NdotV - a2 * NdotV) * NdotV + a2),
        material.roughness > MIRROR_ROUGHNESS_THRESHOLD,
    );
}

fn evaluate_brdf_with_context(ctx: BrdfEvalContext, wi: vec3<f32>) -> vec3<f32> {
    let NdotL = dot(ctx.world_normal, wi);
    if NdotL < 0.0001 || ctx.NdotV < 0.0001 { return vec3(0.0); }
    var brdf = ctx.diffuse * NdotL;

    if ctx.specular_enabled {
        let H = normalize(wi + ctx.wo);
        let NdotH = min(dot(ctx.world_normal, H), 1.0);
        let LdotH = dot(wi, H);
        if NdotH >= 0.0001 && LdotH >= 0.0001 {
            let D = D_GGX(ctx.roughness, NdotH);
            let lambdaV = NdotL * ctx.lambda_v_sqrt;
            let lambdaL = ctx.NdotV * sqrt((NdotL - ctx.a2 * NdotL) * NdotL + ctx.a2);
            let V = 0.5 / (lambdaV + lambdaL);
            let s = pow5(saturate(1.0 - LdotH));
            brdf += (D * V * NdotL) * (ctx.specular_a + ctx.specular_b * s);
        }
    }
    return brdf;
}

fn evaluate_diffuse_brdf(wo: vec3<f32>, wi: vec3<f32>, world_normal: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>) -> vec3<f32> {
    let NdotL = dot(world_normal, wi);
    let NdotV = dot(world_normal, wo);
    if NdotL < 0.0001 || NdotV < 0.0001 { return vec3(0.0); }
    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3(material.reflectance));
    let rho = lobe_reflectances(F0_metal, F0_dielectric, material, F_ab);
    return rho.diffuse / PI * NdotL;
}

fn evaluate_specular_brdf(wo: vec3<f32>, wi: vec3<f32>, world_normal: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>) -> vec3<f32> {
    let H = normalize(wi + wo);
    let NdotL = dot(world_normal, wi);
    let NdotH = min(dot(world_normal, H), 1.0);
    let LdotH = dot(wi, H);
    let NdotV = dot(world_normal, wo);
    if NdotL < 0.0001 || NdotH < 0.0001 || LdotH < 0.0001 || NdotV < 0.0001 { return vec3(0.0); }

    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3(material.reflectance));

    if material.roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        let mirror_wi = 2.0 * NdotV * world_normal - wo;
        if distance(mirror_wi, wi) < 0.0001 {
            let F_metal = fresnel(F0_metal, LdotH);
            let F_dielectric = fresnel(F0_dielectric, LdotH);
            return mix(F_dielectric, F_metal, material.metallic);
        } else {
            return vec3(0.0);
        }
    }

    let D = D_GGX(material.roughness, NdotH);
    let Vs = V_SmithGGXCorrelated(material.roughness, NdotV, NdotL);
    let F_metal = fresnel(F0_metal, LdotH);
    let F_dielectric = fresnel(F0_dielectric, LdotH);
    return mix(specular_multiscatter(D, Vs, F_dielectric, F0_dielectric, F_ab, 1.0),
               specular_multiscatter(D, Vs, F_metal, F0_metal, F_ab, 1.0),
               material.metallic) * NdotL;
}

fn brdf_pdf(wo: vec3<f32>, wi: vec3<f32>, world_normal: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>) -> f32 {
    let NdotV = max(dot(world_normal, wo), 0.0001);
    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3(material.reflectance));
    let rho = lobe_reflectances(F0_metal, F0_dielectric, material, F_ab);
    let specular_weight = specular_lobe_sampling_probability(rho, material.perceptual_roughness);
    let diffuse_weight = 1.0 - specular_weight;

    let TBN = orthonormalize(world_normal);
    let T = TBN[0];
    let B = TBN[1];
    let N = TBN[2];

    let wo_tangent = vec3(dot(wo, T), dot(wo, B), dot(wo, N));
    let wi_tangent = vec3(dot(wi, T), dot(wi, B), dot(wi, N));

    let diffuse_pdf = wi_tangent.z / PI;
    let specular_pdf = ggx_vndf_pdf(wo_tangent, wi_tangent, material.roughness);
    return (diffuse_weight * diffuse_pdf) + (specular_weight * specular_pdf);
}

fn fresnel(f0: vec3<f32>, LdotH: f32) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow5(saturate(1.0 - LdotH));
}

/// Scale/bias approximation
fn F_AB(perceptual_roughness: f32, NdotV: f32) -> vec2<f32> {
    return textureSampleLevel(brdf_dfg_lut, brdf_dfg_lut_sampler, vec2<f32>(NdotV, perceptual_roughness), 0.0).rg;
}
