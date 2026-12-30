#[cfg(feature = "compressed_image_saver")]
mod ctt;
#[cfg(feature = "compressed_image_saver")]
mod ctt_helpers;
#[cfg(all(
    feature = "compressed_image_saver_universal",
    not(feature = "compressed_image_saver")
))]
mod universal;

#[cfg(feature = "compressed_image_saver")]
use crate::compressed_image_saver::ctt::CompressedImageSaverCtt;
#[cfg(all(
    feature = "compressed_image_saver_universal",
    not(feature = "compressed_image_saver")
))]
use crate::compressed_image_saver::universal::CompressedImageSaverUniversal;
use crate::{Image, ImageLoader, ImageLoaderSettings};

use bevy_asset::{
    io::Writer,
    saver::{AssetSaver, SavedAsset},
    AssetPath,
};
use bevy_reflect::TypePath;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wgpu_types::TextureFormat;

/// An [`AssetSaver`] for [`Image`] that compresses texture files.
///
/// Compressed textures use less GPU VRAM and improve performance.
///
/// # Platform support
///
/// Two mutually exclusive feature flags control which compression backend is used:
///
/// - **`compressed_image_saver`** — Uses the [`ctt`](https://github.com/cwfitzgerald/ctt)
///   library to compress textures into `BCn` or `ASTC` formats, output as KTX2. Requires a C++
///   compiler; see the [ctt readme](https://github.com/cwfitzgerald/ctt?tab=readme-ov-file#prebuilt-binaries).
///   Outputs BCn by default (for desktop targets). Set
///   `BEVY_COMPRESSED_IMAGE_SAVER_ASTC=1` to output `ASTC` instead (for mobile targets).
///
/// - **`compressed_image_saver_universal`** — Uses `basis-universal` to compress textures into UASTC
///   (Basis Universal) format. This is a GPU-agnostic supercompressed format that can be
///   transcoded at load time to whatever format the target GPU supports, making it suitable for
///   WebGPU and cross-platform distribution in a single file.
///
/// # Runtime feature flags
///
/// The compressed output must also be loadable at runtime. Enable the corresponding feature:
///
/// - **`ktx2` and `zstd`** — Required to load KTX2 files produced by `compressed_image_saver`.
/// - **`basis-universal`** — Required to load Basis Universal files produced by `compressed_image_saver_universal`.
///
/// # Compression format selection (for compressed_image_saver)
///
/// The output format is chosen automatically based on the input texture's channel count and type:
///
/// | Input channels | Output format |
/// |---|---|
/// | 1-channel (`R8Unorm`) | BC4 |
/// | 1-channel snorm (`R8Snorm`) | BC4 snorm |
/// | 2-channel (`Rg8Unorm`) | BC5 |
/// | 2-channel snorm (`Rg8Snorm`) | BC5 snorm |
/// | 16-bit / packed-float HDR (e.g. `Rgba16Float`, `Rgb9e5Ufloat`, `Rg11b10Ufloat`) | BC6H |
/// | 4-channel LDR (e.g. `Rgba8Unorm`) | BC7, or BC1 (see [Quality](#quality-for-compressed_image_saver)) |
/// | 4-channel sRGB (e.g. `Rgba8UnormSrgb`) | BC7 sRGB, or BC1 sRGB (see [Quality](#quality-for-compressed_image_saver)) |
/// | Integer, 32-bit float, ≥16-bit-per-channel normalized, and snorm RGBA formats | Uncompressed KTX2 (passthrough) |
/// | Already compressed (`BCn`, `ASTC`, `ETC2`, `EAC`) | Re-encoded to the same format |
///
/// 8-bit grayscale images load as RGBA by default and compress to BC7.
/// Set `expand_grayscale: false` in the image's `.meta` file to get BC4 or BC5.
///
/// Depth, stencil, and video formats (`NV12`, `P010`) are not supported and will return
/// [`CompressedImageSaverError::UnsupportedFormat`].
///
/// # ASTC override (for compressed_image_saver)
///
/// Set the `BEVY_COMPRESSED_IMAGE_SAVER_ASTC` environment variable to `1` to compress into `ASTC`
/// instead of `BCn`. `ASTC` is natively supported on mobile GPUs (Android, iOS) and some
/// desktop GPUs, while `BCn` is typically only supported on desktop GPUs.
///
/// # Quality (for compressed_image_saver)
///
/// [`CompressedImageSaverSettings::quality`] trades quality for size per texture. It applies to
/// both `BCn` and `ASTC`:
///
/// | Quality | `BCn` | `ASTC` |
/// |---|---|---|
/// | [`ImageCompressorQuality::High`] | BC7 (8 bits per pixel) | `4x4` blocks (8 bits per pixel) |
/// | [`ImageCompressorQuality::Low`] | BC1 (4 bits per pixel) | `8x8` blocks (2 bits per pixel) |
///
/// Exceptions for [`ImageCompressorQuality::Low`]:
///
/// - `BCn` only has a smaller format for opaque 4-channel LDR textures. Textures with
///   transparent texels still use BC7, and normal maps, 1-channel, 2-channel, and HDR textures
///   use the same format as [`ImageCompressorQuality::High`].
/// - `ASTC` uses `4x4` blocks if the width or height is not a multiple of 8, because GPU textures
///   must be a multiple of the block size.
///
/// # Mipmap generation
///
/// Both backends generate a full mip chain automatically when processing the image. This prevents
/// aliasing when textures are viewed at a distance, and increases GPU cache hits, improving
/// rendering performance. This can be disabled per-texture via [`CompressedImageSaverSettings::generate_mipmaps`].
///
/// # Settings
///
/// Per-texture behavior is configured via [`CompressedImageSaverSettings`] (`is_normal_map`,
/// `input_alpha_mode`, `output_alpha_mode`, `generate_mipmaps`, `quality`). The defaults are tuned for color textures; you
/// **must** review these for every texture you compress — `is_normal_map` must be set to true
/// for normal maps, and the wrong alpha mode produces colored fringes at transparent
/// edges. See the field docs for details.
#[derive(TypePath, Default)]
#[expect(clippy::doc_markdown, reason = "clippy does not like unquoted BCn")]
pub struct CompressedImageSaver {
    #[cfg(feature = "compressed_image_saver")]
    inner: CompressedImageSaverCtt,
    #[cfg(all(
        feature = "compressed_image_saver_universal",
        not(feature = "compressed_image_saver")
    ))]
    inner: CompressedImageSaverUniversal,
}

impl AssetSaver for CompressedImageSaver {
    type Asset = Image;

    type Settings = CompressedImageSaverSettings;
    type OutputLoader = ImageLoader;
    type Error = CompressedImageSaverError;

    async fn save(
        &self,
        writer: &mut Writer,
        asset: SavedAsset<'_, '_, Self::Asset>,
        settings: &Self::Settings,
        asset_path: AssetPath<'_>,
    ) -> Result<ImageLoaderSettings, Self::Error> {
        let is_srgb = asset.texture_descriptor.format.has_srgb_suffix();
        if settings.is_normal_map && is_srgb {
            return Err(CompressedImageSaverError::NormalMapMustBeLinear(
                asset.texture_descriptor.format,
            ));
        }

        self.inner.save(writer, asset, settings, asset_path).await
    }
}

/// Settings for [`CompressedImageSaver`].
#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct CompressedImageSaverSettings {
    /// Whether the input texture is a tangent-space normal map.
    ///
    /// Defaults to `false`. Leave as false for color, roughness, metallic, occlusion, and other
    /// non-normal map textures.
    pub is_normal_map: bool,
    /// The alpha mode the source image is authored in.
    ///
    /// Set this to match how the input texture stores its alpha channel. If the input does not
    /// match `output_alpha_mode`, the saver converts between the two before compression.
    ///
    /// Defaults to [`ImageCompressorAlphaMode::Straight`], which is how most image editors and asset pipelines
    /// produce textures.
    pub input_alpha_mode: ImageCompressorAlphaMode,
    /// The alpha mode the compressed output should use.
    ///
    /// With straight alpha, the RGB values of fully-transparent texels still consume endpoint
    /// precision in block-compressed formats and can bleed into neighboring opaque texels under
    /// texture filtering, producing colored fringes at transparent edges. Premultiplying forces
    /// transparent texels to zero RGB, which avoids both problems.
    ///
    /// Defaults to [`ImageCompressorAlphaMode::Premultiplied`]. Materials sampling this texture must be
    /// configured with `bevy_material::AlphaMode::Premultiplied` (or another premultiplied-blend
    /// mode) so the blend state matches.
    pub output_alpha_mode: ImageCompressorAlphaMode,
    /// Whether to generate a full mip chain for the compressed output.
    ///
    /// Defaults to `true`. Mipmaps prevent aliasing when textures are minified and improve GPU
    /// cache locality, so they are almost always wanted for material textures.
    pub generate_mipmaps: bool,
    /// Trades quality for texture size, for both `BCn` and `ASTC` output.
    ///
    /// Defaults to [`ImageCompressorQuality::High`]. Ignored by the
    /// `compressed_image_saver_universal` backend.
    pub quality: ImageCompressorQuality,
}

impl Default for CompressedImageSaverSettings {
    fn default() -> Self {
        Self {
            is_normal_map: false,
            input_alpha_mode: ImageCompressorAlphaMode::Straight,
            output_alpha_mode: ImageCompressorAlphaMode::Premultiplied,
            generate_mipmaps: true,
            quality: ImageCompressorQuality::High,
        }
    }
}

/// Alpha mode of an [`Image`] for use with [`CompressedImageSaver`].
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ImageCompressorAlphaMode {
    /// The image has an alpha channel that is stored independently of the RGB channels.
    Straight,
    /// The image has an alpha channel, and the RGB channels have been premultiplied by the alpha value.
    Premultiplied,
    /// The image has no alpha channel.
    Opaque,
}

/// Quality of the compressed output of [`CompressedImageSaver`].
///
/// See the [`CompressedImageSaver`] docs for the formats each level uses.
#[derive(Serialize, Deserialize, Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageCompressorQuality {
    /// Best quality. Uses BC7 or `ASTC` `4x4` for color textures.
    #[default]
    High,
    /// Smaller textures with more visible compression artifacts. Uses BC1 or `ASTC` `8x8` where
    /// possible.
    Low,
}

/// Errors encountered when writing compressed images via [`CompressedImageSaver`].
#[non_exhaustive]
#[derive(Debug, Error, TypePath)]
pub enum CompressedImageSaverError {
    /// I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The underlying compression library returned an error.
    #[error(transparent)]
    CompressionFailed(Box<dyn core::error::Error + Send + Sync>),
    /// Attempted to save an image with uninitialized data.
    #[error("Cannot compress an uninitialized image")]
    UninitializedImage,
    /// The texture format is not supported for compression.
    #[error("Unsupported texture format for compression: {0:?}")]
    UnsupportedFormat(TextureFormat),
    /// `is_normal_map` was set, but the input [`Image`]'s `texture_descriptor.format` is an sRGB
    /// variant (e.g. `Rgba8UnormSrgb`). Normal maps must be stored as linear vector data. Typically this means
    /// configuring the [`ImageLoaderSettings`] with `is_srgb: false` for this image.
    #[error(
        "Cannot compress an sRGB texture ({0:?}) as a normal map; \
         the input Image's texture_descriptor.format must be a non-sRGB (linear) variant"
    )]
    NormalMapMustBeLinear(TextureFormat),
}
