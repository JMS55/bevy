---
title: "`CompressedImageSaver` quality is now set per texture"
pull_requests: []
---

`CompressedImageSaverSettings` has a new `quality: ImageCompressorQuality` field. Add `quality: ImageCompressorQuality::High` or `..Default::default()` to existing struct literals to keep the old output. Existing `.meta` files do not need changes.

The `BEVY_COMPRESSED_IMAGE_SAVER_ASTC` environment variable no longer takes a block size. It is now a toggle: `1` outputs `ASTC` and `0` outputs `BCn`. The block size is chosen per texture by `quality` instead:

- `ImageCompressorQuality::High` replaces `4x4`.
- `ImageCompressorQuality::Low` replaces `8x8`.

The other block sizes are no longer available.
