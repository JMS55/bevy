use std::env;

use ctt::{
    encoders::{
        astcenc::{AstcencSettings, AstcencUsage, NormalSwizzle},
        Encoder,
    },
    AlphaMode, ColorSpace, FormatExt, TargetFormat,
};
use ktx2::Format;
use wgpu_types::TextureFormat;

use super::{
    CompressedImageSaverError, CompressedImageSaverSettings, ImageCompressorAlphaMode,
    ImageCompressorQuality,
};
use crate::{ctt_format::wgpu_to_ctt_texture_format, Image};

/// Whether `BEVY_COMPRESSED_IMAGE_SAVER_ASTC` is set to output `ASTC` instead of `BCn`.
pub fn astc_enabled() -> Result<bool, CompressedImageSaverError> {
    let Ok(val) = env::var("BEVY_COMPRESSED_IMAGE_SAVER_ASTC") else {
        return Ok(false);
    };

    match val.trim() {
        "" | "1" => Ok(true),
        "0" => Ok(false),
        other => Err(CompressedImageSaverError::CompressionFailed(
            format!(
                "Invalid BEVY_COMPRESSED_IMAGE_SAVER_ASTC value: {other:?}. Expected 0 or 1. \
                To change the ASTC block size, use CompressedImageSaverSettings::quality"
            )
            .into(),
        )),
    }
}

/// Returns the `(unorm, hdr)` ASTC formats for the image.
fn choose_astc_block(image: &Image, quality: ImageCompressorQuality) -> (Format, Format) {
    // wgpu requires texture sizes to be a multiple of the block size
    let fits_8x8 = image.width().is_multiple_of(8) && image.height().is_multiple_of(8);
    if quality == ImageCompressorQuality::Low && fits_8x8 {
        (Format::ASTC_8x8_UNORM_BLOCK, Format::ASTC_8x8_SFLOAT_BLOCK)
    } else {
        (Format::ASTC_4x4_UNORM_BLOCK, Format::ASTC_4x4_SFLOAT_BLOCK)
    }
}

/// Whether a 4-channel LDR image has no transparency.
fn is_opaque(image: &Image, settings: &CompressedImageSaverSettings) -> bool {
    if settings.input_alpha_mode == ImageCompressorAlphaMode::Opaque
        || settings.output_alpha_mode == ImageCompressorAlphaMode::Opaque
    {
        return true;
    }

    // Alpha is in the top bits of the last byte
    let alpha_mask = match image.texture_descriptor.format {
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb => 0xff,
        TextureFormat::Rgb10a2Unorm => 0xc0,
        _ => return false,
    };
    image.data.as_ref().is_some_and(|data| {
        data.as_chunks::<4>()
            .0
            .iter()
            .all(|texel| texel[3] & alpha_mask == alpha_mask)
    })
}

pub fn choose_ctt_compressed_format(
    image: &Image,
    color_space: ColorSpace,
    settings: &CompressedImageSaverSettings,
    astc: bool,
) -> Result<TargetFormat, CompressedImageSaverError> {
    let input = image.texture_descriptor.format;
    let astc_block = astc.then(|| choose_astc_block(image, settings.quality));

    // Normal maps go to a two-channel format (X, Y) regardless of the input's channel count
    if settings.is_normal_map {
        return Ok(match astc_block {
            Some((astc_unorm, _)) => TargetFormat::Compressed {
                encoder: Encoder::Astcenc(AstcencSettings {
                    usage: AstcencUsage::NormalMap {
                        swizzle: NormalSwizzle::Bc5Compat,
                    },
                    ..Default::default()
                }),
                format: astc_unorm,
            },
            None => TargetFormat::Compressed {
                encoder: Encoder::Auto,
                format: Format::BC5_UNORM_BLOCK,
            },
        });
    }

    let format = match input {
        // 1-channel snorm (ASTC has no snorm variant, pass through uncompressed if ASTC is preferred)
        TextureFormat::R8Snorm => {
            if astc_block.is_some() {
                return Ok(TargetFormat::Uncompressed(ctt_format(input)?));
            }
            Format::BC4_SNORM_BLOCK
        }

        // 1-channel
        TextureFormat::R8Unorm => {
            if let Some((astc_unorm, _)) = astc_block {
                astc_unorm
            } else {
                Format::BC4_UNORM_BLOCK
            }
        }

        // 2-channel snorm (ASTC has no snorm variant, pass through uncompressed if ASTC is preferred)
        TextureFormat::Rg8Snorm => {
            if astc_block.is_some() {
                return Ok(TargetFormat::Uncompressed(ctt_format(input)?));
            }
            Format::BC5_SNORM_BLOCK
        }

        // 2-channel
        TextureFormat::Rg8Unorm => {
            if let Some((astc_unorm, _)) = astc_block {
                astc_unorm
            } else {
                Format::BC5_UNORM_BLOCK
            }
        }

        // HDR / float formats
        TextureFormat::Rgb9e5Ufloat
        | TextureFormat::Rg11b10Ufloat
        | TextureFormat::R16Float
        | TextureFormat::Rg16Float
        | TextureFormat::Rgba16Float => {
            if let Some((_, astc_hdr)) = astc_block {
                astc_hdr
            } else {
                Format::BC6H_UFLOAT_BLOCK
            }
        }

        // 4-channel LDR
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::Rgb10a2Unorm => {
            if let Some((astc_unorm, _)) = astc_block {
                astc_unorm
            } else if settings.quality == ImageCompressorQuality::Low && is_opaque(image, settings)
            {
                Format::BC1_RGBA_UNORM_BLOCK
            } else {
                Format::BC7_UNORM_BLOCK
            }
        }

        // Already compressed -> re-encode to the same format
        TextureFormat::Bc1RgbaUnorm
        | TextureFormat::Bc1RgbaUnormSrgb
        | TextureFormat::Bc2RgbaUnorm
        | TextureFormat::Bc2RgbaUnormSrgb
        | TextureFormat::Bc3RgbaUnorm
        | TextureFormat::Bc3RgbaUnormSrgb
        | TextureFormat::Bc4RUnorm
        | TextureFormat::Bc4RSnorm
        | TextureFormat::Bc5RgUnorm
        | TextureFormat::Bc5RgSnorm
        | TextureFormat::Bc6hRgbUfloat
        | TextureFormat::Bc6hRgbFloat
        | TextureFormat::Bc7RgbaUnorm
        | TextureFormat::Bc7RgbaUnormSrgb
        | TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm
        | TextureFormat::Astc { .. } => ctt_format(input)?,

        // Integer, high-precision, and float formats -> pass through uncompressed
        TextureFormat::R8Uint
        | TextureFormat::R8Sint
        | TextureFormat::R16Uint
        | TextureFormat::R16Sint
        | TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::R32Uint
        | TextureFormat::R32Sint
        | TextureFormat::R32Float
        | TextureFormat::R64Uint
        | TextureFormat::Rg8Uint
        | TextureFormat::Rg8Sint
        | TextureFormat::Rg16Uint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rg16Unorm
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rg32Uint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rg32Float
        | TextureFormat::Rgba8Uint
        | TextureFormat::Rgba8Sint
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Rgba16Uint
        | TextureFormat::Rgba16Sint
        | TextureFormat::Rgba16Unorm
        | TextureFormat::Rgba16Snorm
        | TextureFormat::Rgba32Uint
        | TextureFormat::Rgba32Sint
        | TextureFormat::Rgba32Float
        | TextureFormat::Rgb10a2Uint => {
            return Ok(TargetFormat::Uncompressed(ctt_format(input)?));
        }

        // Depth/stencil and video formats cannot be compressed
        TextureFormat::Stencil8
        | TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth24PlusStencil8
        | TextureFormat::Depth32Float
        | TextureFormat::Depth32FloatStencil8
        | TextureFormat::NV12
        | TextureFormat::P010 => {
            return Err(CompressedImageSaverError::UnsupportedFormat(input));
        }
    };

    Ok(TargetFormat::Compressed {
        encoder: Encoder::Auto,
        format: format.with_color_space(color_space),
    })
}

pub fn ctt_format(input: TextureFormat) -> Result<Format, CompressedImageSaverError> {
    wgpu_to_ctt_texture_format(input).ok_or(CompressedImageSaverError::UnsupportedFormat(input))
}

pub fn bevy_to_ctt_alpha_mode(alpha_mode: ImageCompressorAlphaMode) -> AlphaMode {
    match alpha_mode {
        ImageCompressorAlphaMode::Straight => AlphaMode::Straight,
        ImageCompressorAlphaMode::Premultiplied => AlphaMode::Premultiplied,
        ImageCompressorAlphaMode::Opaque => AlphaMode::Opaque,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::RenderAssetUsages;
    use wgpu_types::{Extent3d, TextureDimension};

    fn image(size: u32, texel: &[u8], format: TextureFormat) -> Image {
        Image::new_fill(
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            texel,
            format,
            RenderAssetUsages::default(),
        )
    }

    fn choose(image: &Image, settings: &CompressedImageSaverSettings, astc: bool) -> Format {
        let color_space = if image.texture_descriptor.format.has_srgb_suffix() {
            ColorSpace::Srgb
        } else {
            ColorSpace::Linear
        };
        match choose_ctt_compressed_format(image, color_space, settings, astc).unwrap() {
            TargetFormat::Compressed { format, .. } | TargetFormat::Uncompressed(format) => format,
        }
    }

    fn low() -> CompressedImageSaverSettings {
        CompressedImageSaverSettings {
            quality: ImageCompressorQuality::Low,
            ..Default::default()
        }
    }

    #[test]
    fn high_quality_is_the_default() {
        let settings = CompressedImageSaverSettings::default();
        let image = image(8, &[255; 4], TextureFormat::Rgba8UnormSrgb);
        assert_eq!(choose(&image, &settings, false), Format::BC7_SRGB_BLOCK);
        assert_eq!(choose(&image, &settings, true), Format::ASTC_4x4_SRGB_BLOCK);
    }

    #[test]
    fn low_quality_uses_smaller_formats() {
        let image = image(8, &[255; 4], TextureFormat::Rgba8UnormSrgb);
        assert_eq!(choose(&image, &low(), false), Format::BC1_RGBA_SRGB_BLOCK);
        assert_eq!(choose(&image, &low(), true), Format::ASTC_8x8_SRGB_BLOCK);
    }

    #[test]
    fn low_quality_keeps_bc7_for_transparency() {
        let transparent = image(8, &[255, 255, 255, 254], TextureFormat::Rgba8Unorm);
        assert_eq!(choose(&transparent, &low(), false), Format::BC7_UNORM_BLOCK);

        let settings = CompressedImageSaverSettings {
            input_alpha_mode: ImageCompressorAlphaMode::Opaque,
            ..low()
        };
        assert_eq!(
            choose(&transparent, &settings, false),
            Format::BC1_RGBA_UNORM_BLOCK
        );

        let opaque = image(8, &[0, 0, 0, 0xc0], TextureFormat::Rgb10a2Unorm);
        assert_eq!(choose(&opaque, &low(), false), Format::BC1_RGBA_UNORM_BLOCK);
        let transparent = image(8, &[0, 0, 0, 0x80], TextureFormat::Rgb10a2Unorm);
        assert_eq!(choose(&transparent, &low(), false), Format::BC7_UNORM_BLOCK);
    }

    #[test]
    fn low_quality_astc_respects_block_size() {
        let image = image(12, &[255; 4], TextureFormat::Rgba8Unorm);
        assert_eq!(choose(&image, &low(), true), Format::ASTC_4x4_UNORM_BLOCK);
    }

    #[test]
    fn low_quality_normal_maps() {
        let settings = CompressedImageSaverSettings {
            is_normal_map: true,
            ..low()
        };
        let image = image(8, &[128, 128, 255, 255], TextureFormat::Rgba8Unorm);
        assert_eq!(choose(&image, &settings, false), Format::BC5_UNORM_BLOCK);
        assert_eq!(
            choose(&image, &settings, true),
            Format::ASTC_8x8_UNORM_BLOCK
        );
    }
}
