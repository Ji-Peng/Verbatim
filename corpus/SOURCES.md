# Real C2PA Camera JPEG Evaluation Corpus (23 Files)

This corpus lists the **23 real-world C2PA-signed JPEG files** evaluated in the paper. The photographs themselves are third-party copyrighted works and are **not** redistributed in this repository; their exact SHA-256 digests are pinned in [`real.sha256`](real.sha256).

## File Sources, Licences, and Expected Verdicts

| File | Vendor / Model / Firmware (Claim Generator) | Public URL | Licence / Terms | Geometry & Binding | Expected Verdict |
|---|---|---|---|---|---|
| `pixel10-1.jpg` | Google Pixel 10 (`Google C2PA SDK 781252796:790960477`, 2025) | Third-party original (not publicly redistributed; see `pixel10-2025jul-single.jpg` below for a public `3072x4080` Pixel 10 sample) | Third-party original | `3072x4080` 4:2:0, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10-2.jpg` | Google Pixel 10 (`Google C2PA SDK 781252796:796157346`, 2025) | Third-party original (not publicly redistributed; see public `multi-asset` Pixel 10 samples below) | Third-party original | `4000x3000` 4:2:0, `c2pa.hash.multi-asset` | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10-3.jpg` | Google Pixel 10 (`Google C2PA SDK 781252796:796157346`, 2025) | Third-party original (not publicly redistributed; see public `multi-asset` Pixel 10 samples below) | Third-party original | `4000x3000` 4:2:0, `c2pa.hash.multi-asset` | **Accepted** (coeff, half-scale, RGB box) |
| `nikon-20221019-building.jpeg` | Nikon Z 9 (`Adobe MAX 2022`, `c2pa-rs/0.14.0`) | `https://github.com/c2pa-org/public-testfiles` (Nikon Z 9 2022 public C2PA sample) | CC BY-SA 4.0 | `4128x2752` 4:2:2, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box) |
| `truepic-20230212-camera.jpg` | Truepic Lens SDK (`libc2pa/2.5.1`, Pixel 5) | `https://github.com/c2pa-org/public-testfiles` (Truepic Lens 2023 public C2PA sample) | CC BY-SA 4.0 | `4032x3024` 4:2:0, `c2pa.hash.data` (`SOI`-prefix excl) | **Accepted** (coeff, half-scale, RGB box) |
| `truepic-20230212-landscape.jpg` | Truepic Lens SDK (`libc2pa/2.5.1`, Pixel 5) | `https://github.com/c2pa-org/public-testfiles` (Truepic Lens 2023 public C2PA sample) | CC BY-SA 4.0 | `4032x3024` 4:2:0, `c2pa.hash.data` (`SOI`-prefix excl) | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10-2025jul-single.jpg` | Google Pixel 10 series (`HDR+ 1.0.780077845zd`, SDK `780041847:780077845`, Jul 2025) | `https://raw.githubusercontent.com/c2pa-org/public-testfiles/sherifhanna-google/v2.2-conformant-samples/2.2/image/good/jpeg/c.jpg` | CC BY-SA 4.0 (C2PA PR #29) | `3072x4080` 4:2:0, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10pro-2025aug-11excl.jpg` | Google Pixel 10 Pro (`HDR+ 1.0.793865596zd`, SDK `781252796:793865596`, Aug 2025) | `https://raw.githubusercontent.com/c2pa-org/public-testfiles/sherifhanna-google/v2.2-conformant-samples/2.2/image/good/jpeg/d.jpg` | CC BY-SA 4.0 (C2PA PR #29) | `4080x3072` 4:2:0, `c2pa.hash.multi-asset` | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10pro-2025sep-sparta.jpg` | Google Pixel 10 Pro (`HDR+ 1.0.803700679zd`, SDK `781252796:803700679`, Sep 2025) | `https://upload.wikimedia.org/wikipedia/commons/3/3f/Holy_Trinity_Orthodox_Church_%28Agia_Triada%29%2C_Xirokambi%2C_Sparta%2C_Greece.jpg` | CC BY 4.0 | `4080x3072` 4:2:0, `c2pa.hash.multi-asset` | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10-2025nov-harbour.jpg` | Google Pixel 10 (`HDR+ 1.0.821848803zd`, SDK `805093466:821848803`, Nov 2025) | `https://upload.wikimedia.org/wikipedia/commons/6/60/Harbourside_Residences_tower_construction%2C_November_2025.jpg` | CC BY-SA 4.0 | `2256x4000` 4:2:0, `c2pa.hash.multi-asset` (interior GPS excl) | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10a-2026sep.jpg` | Google Pixel 10a (`HDR+ 1.0.888945374zd`, SDK `865597516:888945374`, Sep 2026) | `https://raw.githubusercontent.com/Antz78/c2pa-test-AFP/main/PHOTOS/PXL_20260919_120202065.jpg.jpeg` | Public GitHub test gallery (no explicit licence) | `3000x4000` 4:2:0, `c2pa.hash.multi-asset` (interior GPS excl) | **Accepted** (coeff, half-scale, RGB box) |
| `pixel10pro-2026nov-oslo.jpg` | Google Pixel 10 Pro (`HDR+ 1.0.936816820zd`, SDK `912750169:936816820`, Nov 2026) | `https://upload.wikimedia.org/wikipedia/commons/4/46/GOLF_%28band%29_performing_at_Sentrum_Scene%2C_Oslo_%282026-11-14%29_-_17.jpg` | CC BY-SA 4.0 | `8160x4590` 4:2:0, `c2pa.hash.multi-asset` (interior GPS excl) | **Accepted** (coeff, half-scale, RGB box) |
| `canon-eos-r1-fw1.3.0.jpg` | Canon EOS R1 (`Canon EOS R1/1.3.0`, Nov 2026, in-camera) | `https://raw.githubusercontent.com/Antz78/c2pa-test-AFP/main/PHOTOS/THSX7921.JPG` | Public GitHub AFP test gallery (no explicit licence) | `6000x4000` 4:2:2, `c2pa.hash.data` (interior EXIF/XMP excl) | **Accepted** (coeff, half-scale, RGB box) |
| `nikon-z6iii-fwC2.01.jpg` | Nikon Z6 III (`Ver.C2.01`, `c2pa-rs/0.48.2`, Oct 2026, in-camera) | `https://raw.githubusercontent.com/Antz78/c2pa-test-AFP/main/PHOTOS/D36K4MF-org.jpg` | Public GitHub AFP test gallery (no explicit licence) | `6048x4032` 4:2:2, `c2pa.hash.data` (`SOI`-prefix excl) | **Accepted** (coeff, half-scale, RGB box) |
| `nikon-z9-fwA5.0d-boxhash.jpg` | Nikon Z 9 (`Ver.A5.0d`, `Nikon_Contents_Authenticity_Support/0.1.0 c2pa-rs/0.27.1`, Jan 2025, in-camera) | `https://raw.githubusercontent.com/Antz78/c2pa-test-AFP/main/PHOTOS/36UX28A-org.jpg` | Public GitHub AFP test gallery (no explicit licence) | `5392x3592` 4:2:2, `c2pa.hash.boxes` (7 boxes) | **Accepted** (coeff, half-scale; height not mult-16 for 4:2:2 RGB box) |
| `nikon-z9-fwC5.30.jpg` | Nikon Z 9 (`Ver.C5.30`, `c2pa-rs/0.48.2`, Nov 2026, in-camera) | `https://raw.githubusercontent.com/Antz78/c2pa-test-AFP/main/PHOTOS/DSC_1924-1794501288515-processed.JPG` | Public GitHub AFP test gallery (no explicit licence) | `4128x2752` 4:2:2, `c2pa.hash.data` (`SOI`-prefix excl) | **Accepted** (coeff, half-scale, RGB box) |
| `nikon-z9-afp-iptc.jpg` | Nikon Z 9 `Ver.05.00` -> AFP `c2patool/0.9.8` (`c2pa-rs/0.34.0`, Jul 2024) | `https://iptc.org/std/MediaProvenance/SampleContent/AFP/AFPPhotoSigned4Iptc.jpg` | IPTC public Media Provenance Sample Content | `8256x5504` 4:2:2, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box) |
| `leica-m11p-fw2.6.1-cc0.jpg` | Leica M11-P (`2.6.1`, `lc_c2pa/v1.15.0`, May 2026, in-camera) | `https://upload.wikimedia.org/wikipedia/commons/8/85/Jeune_homme_jouant_avec_une_borne_d%27incendie.jpg` | CC0 1.0 (Public Domain) | `9504x6320` 4:2:2, `c2pa.hash.data` (interior XMP excl) | **Rejected: digest mismatch** (passes layout check; file modified pre-upload, also rejected by `c2pa-rs`) |
| `apple-iphone12-iptc.jpg` | Apple iPhone 12 mini (`iOS 17.4.1`) -> `iptc_c2pa_signing_tool/0.1.0` (Apr 2024) | `https://iptc.org/std/MediaProvenance/SampleContent/IPTC/iptc-board-signed.jpg` | IPTC public Media Provenance Sample Content | `4032x3024` 4:2:0, `c2pa.hash.data` | **Rejected: invalid C2PA COSE signature** (passes JPEG layout check with `DRI=252` and SHA-256 digest match; upstream prototype has an invalid PS256 COSE signature) |
| `sony-a7siii-cbc-lr.jpg` | Sony Alpha 7S III (`ILCE-7SM3`) -> Lightroom 4.4 -> `CBC/Radio-Canada libc2pa/3.8.19` (Nov 2024) | `https://iptc.org/std/MediaProvenance/SampleContent/CBC-Radio-Canada/c2pa_DSC01525.jpg` | IPTC public Media Provenance Sample Content | `4000x2672` 4:4:4, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box; 4:4:4, `DRI=500`, custom `DHT`) |
| `fujifilm-xh2s-lr-wc.jpg` | Fujifilm X-H2S -> `lightroom_classic/15.1` (Jan 2026) | `https://upload.wikimedia.org/wikipedia/commons/5/52/Yellow_buoys%2C_Agios_Ioannis_Beach%2C_Tinos%2C_Greece_julesvernex2-2.jpg` | CC BY-SA 4.0 | `3864x3864` 4:4:4, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box; 4:4:4, `DRI=483`, custom `DHT`) |
| `leica-m11p-captureone.jpg` | Leica M11-P `2.0.1` (`lc_c2pa/v1.6.1`) -> Capture One `16.5.5.2701` (`c2pa-rs/0.33.0`) | `https://carlseibert.com/wp-content/uploads/2025/02/L1000035_signed.jpg` | Public blog demo (© Carl Seibert) | `2048x1538` 4:4:4, `c2pa.hash.data` | **Accepted** (coeff, half-scale, RGB box; 4:4:4, custom `DHT`) |
| `dw-vita-progressive.jpg` | Photoshop `25.7.0` -> DW VITA Transcoding `c2patool/0.9.12` (`c2pa-rs/0.37.0`) | `https://iptc.org/std/MediaProvenance/SampleContent/DW/Natibindini_statue_c2pa.jpg` | IPTC public Media Provenance Sample Content | `2603x1735` 4:4:4, `c2pa.hash.data` | **Rejected: progressive `SOF2`** (7 scans; non-baseline progressive DCT is unsupported) |

## Summary of Expected Verdicts

- **20 / 23 accepted end-to-end** (`extract-claim` + `prove-edit --check-only` with exact SHA-256 digest match across `c2pa.hash.data`, primary-part `c2pa.hash.multi-asset`, and `c2pa.hash.boxes`, including baseline `SOF0` JPEGs with `DRI`/`RST` restart intervals, custom `DHT` tables, and `4:4:4` subsampling):
  - `9 / 9` Google Pixel 10 / 10 Pro / 10a captures (`9.0–37.5 MP`, 4:2:0)
  - `1 / 1` Canon EOS R1 (`24.0 MP`, 4:2:2)
  - `5 / 5` Nikon Z6 III / Z 9 captures (`11.4–45.4 MP`, 4:2:2, including `c2pa.hash.boxes`)
  - `2 / 2` Truepic Lens captures (`12.2 MP`, 4:2:0)
  - `1 / 1` Sony Alpha 7S III / Lightroom + CBC `libc2pa` (`10.7 MP`, 4:4:4, `DRI=500`, custom `DHT`)
  - `1 / 1` Fujifilm X-H2S / Lightroom Classic (`14.9 MP`, 4:4:4, `DRI=483`, custom `DHT`)
  - `1 / 2` Leica M11-P (`3.1 MP`, 4:4:4, Capture One custom `DHT`; the second Leica file was modified pre-upload)
  - `20 / 20` accepted captures pass whole-image `--resize 2 --filter halfscale` (`4:2:0`, `4:2:2`, and `4:4:4`, committed size `m <= 37`), and `19 / 20` pass `--resize 2 --filter box` (only `nikon-z9-fwA5.0d-boxhash.jpg` is declined for RGB box because its height `3592` is not a multiple of 16).
- **3 / 23 not accepted** (`22 / 23` pass `prove-edit --check-only` JPEG layout and circuit planning):
  - `1` pre-upload modified file (`leica-m11p-fw2.6.1-cc0.jpg`): passes structural/layout check, rejected by SHA-256 digest mismatch against its manifest.
  - `1` file with an invalid upstream COSE signature (`apple-iphone12-iptc.jpg`): passes JPEG layout check (`DRI=252`) and SHA-256 digest match, rejected by `extract-claim` due to an invalid PS256 COSE signature in the upstream IPTC prototype.
  - `1` file with progressive `SOF2` encoding (`dw-vita-progressive.jpg`): the sole JPEG-codestream rejection.

## Downloading and Verifying the Corpus

Download any or all of the public files above into `corpus/real/` using their exact filenames from `corpus/real.sha256`, for example:

```bash
mkdir -p corpus/real
curl -L -o corpus/real/pixel10-2025jul-single.jpg \
  "https://raw.githubusercontent.com/c2pa-org/public-testfiles/sherifhanna-google/v2.2-conformant-samples/2.2/image/good/jpeg/c.jpg"
# ...repeat for any additional files from the table above...

# Verify SHA-256 digests of every downloaded file:
(cd corpus/real && sha256sum -c --ignore-missing ../real.sha256)

# Run extract-claim + prove-edit --check-only and print the per-file verdict table:
bash scripts/artifact/check-real.sh
```

To verify full X.509 certificate chains and RFC 3161 timestamps (`sigTst`/`sigTst2`, needed for short-lived Google Pixel 10 per-capture leaves) with `verify-provenance --trust <ca.pem> --tsa-trust <tsa.pem>`, obtain the official C2PA conformance trust lists (`C2PA-TRUST-LIST.pem` and `C2PA-TSA-TRUST-LIST.pem`) from `https://github.com/c2pa-org/conformance-public/tree/main/trust-list`. `verify-claim <file> --trust C2PA-TRUST-LIST.pem --tsa-trust C2PA-TSA-TRUST-LIST.pem` checks one file's claim under the same strict capture-only policy; the 9 Pixel 10 files pass under these lists, and Canon EOS R1, Nikon Z6 III, and Nikon Z 9 `fwC5.30` pass once the legacy interim list `https://contentcredentials.org/trust/anchors.pem` is added (12/20 total, matching Section 8 of the paper).
