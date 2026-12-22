//! `verify-provenance <proof> <statement.json> <edited.jpg> <claim.c2pa-claim> (--trust anchors.pem | --allow-untrusted) [--tsa-trust tsa-anchors.pem] [--mode zk|fast|secure_zk] [--filter box|halfscale]`
//!
//! Verifies both the `verbatim-jpeg` edit proof (without the original JPEG) and the C2PA
//! public claim, and confirms that the proof statement's public digest and exclusion ranges
//! match the C2PA manifest's hard-binding asset hash and exclusions.
//!
//! By default, verification enforces the zero-knowledge proof profile (`--mode zk`) and rejects
//! unless `--trust <anchors.pem>` is supplied and the certificate chain anchors to one of those
//! certificates. Pass `--allow-untrusted` to explicitly opt out of trust-anchor verification
//! (reported distinctly as cryptographically valid with trust not established). Pass
//! `--filter <box|halfscale>` to require a resize edit using that exact downscale filter.
//!
//! Pass `--tsa-trust <tsa-anchors.pem>` to supply PEM-encoded RFC 3161 Time Stamping Authority
//! (TSA) trust anchors (matching `VerifyOptions::with_tsa_trust_anchors`). When supplied,
//! embedded `sigTst` / `sigTst2` timestamp tokens are verified against those TSA anchors so
//! short-lived or expired camera leaf certificates (such as Google Pixel 10 per-capture leaves)
//! are validated at the verified TSA `genTime` instead of the current system clock.

use std::time::Instant;

use verbatim_c2pa::{
    AssertionHashStatus, ChainStatus, ProvenanceOutcome, SignatureStatus, TimeStatus,
    TrustAnchorStatus, VerifyOptions, load_trust_anchors_pem, verify_provenance_with_options,
};
use verbatim_jpeg::{ProofMode, ResizeFilter};

const USAGE: &str = "usage: verify-provenance <proof> <statement.json> <edited.jpg> <claim.c2pa-claim> (--trust anchors.pem | --allow-untrusted) [--tsa-trust tsa-anchors.pem] [--camera-allowlist signers.pem] [--allow-non-capture] [--mode zk|fast|secure_zk] [--filter box|halfscale]";

const MAX_CLI_FILE_BYTES: u64 = 256 * 1024 * 1024;

fn fail(msg: String) -> ! {
    eprintln!("verify-provenance: {msg}");
    std::process::exit(1);
}

fn read_bounded(p: &str) -> Vec<u8> {
    let meta = std::fs::metadata(p).unwrap_or_else(|e| fail(format!("stat {p}: {e}")));
    if meta.len() > MAX_CLI_FILE_BYTES {
        fail(format!(
            "file {p} ({} bytes) exceeds maximum {MAX_CLI_FILE_BYTES} bytes",
            meta.len()
        ));
    }
    std::fs::read(p).unwrap_or_else(|e| fail(format!("read {p}: {e}")))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<String> = Vec::new();
    let mut trust_path: Option<String> = None;
    let mut tsa_trust_path: Option<String> = None;
    let mut camera_allowlist_path: Option<String> = None;
    let mut allow_untrusted = false;
    let mut allow_non_capture = false;
    let mut required_mode = ProofMode::ZeroKnowledge;
    let mut required_filter: Option<ResizeFilter> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--trust" => {
                i += 1;
                let p = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| fail(format!("--trust needs a path\n{USAGE}")));
                trust_path = Some(p);
            }
            "--tsa-trust" => {
                i += 1;
                let p = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| fail(format!("--tsa-trust needs a path\n{USAGE}")));
                tsa_trust_path = Some(p);
            }
            "--camera-allowlist" => {
                i += 1;
                let p = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| fail(format!("--camera-allowlist needs a path\n{USAGE}")));
                camera_allowlist_path = Some(p);
            }
            "--allow-untrusted" => {
                allow_untrusted = true;
            }
            "--allow-non-capture" => {
                allow_non_capture = true;
            }
            "--mode" | "--profile" => {
                let flag = args[i].clone();
                i += 1;
                let m = args
                    .get(i)
                    .unwrap_or_else(|| fail(format!("{flag} needs a value\n{USAGE}")));
                required_mode = ProofMode::parse(m).unwrap_or_else(|e| fail(format!("{e}\n{USAGE}")));
            }
            "--filter" => {
                i += 1;
                let f = args
                    .get(i)
                    .unwrap_or_else(|| fail(format!("--filter needs a value\n{USAGE}")));
                required_filter = Some(
                    ResizeFilter::parse(f).unwrap_or_else(|e| fail(format!("{e}\n{USAGE}"))),
                );
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return;
            }
            s if s.starts_with("--") => fail(format!("unknown flag {s}\n{USAGE}")),
            s => positional.push(s.to_string()),
        }
        i += 1;
    }

    let [proof_path, stmt_path, edited_path, claim_path] = &positional[..] else {
        fail(USAGE.into());
    };

    if trust_path.is_some() && allow_untrusted {
        fail(format!("--trust and --allow-untrusted cannot be combined\n{USAGE}"));
    }

    let read = read_bounded;
    let t = Instant::now();
    let proof_bytes = read(proof_path);
    let stmt_json = String::from_utf8(read(stmt_path))
        .unwrap_or_else(|_| fail("the statement file is not UTF-8".into()));
    let edited_bytes = read(edited_path);
    let claim_bytes = read(claim_path);
    let trust_pem = trust_path.as_deref().map(read);
    let tsa_anchors = match tsa_trust_path.as_deref() {
        Some(p) => {
            let pem = read(p);
            let loaded = load_trust_anchors_pem(&pem)
                .unwrap_or_else(|e| fail(format!("load --tsa-trust {p}: {e}")));
            if loaded.is_empty() {
                fail(format!("--tsa-trust {p}: PEM contains no certificates"));
            }
            loaded
        }
        None => Vec::new(),
    };

    let camera_allowlist = match camera_allowlist_path.as_deref() {
        Some(p) => {
            let pem = read(p);
            let loaded = load_trust_anchors_pem(&pem)
                .unwrap_or_else(|e| fail(format!("load --camera-allowlist {p}: {e}")));
            if loaded.is_empty() {
                fail(format!("--camera-allowlist {p}: PEM contains no certificates"));
            }
            loaded
        }
        None => Vec::new(),
    };

    let mut options = if allow_untrusted {
        VerifyOptions::allow_untrusted()
    } else {
        VerifyOptions::strict()
    }
    .with_required_mode(required_mode);
    if allow_non_capture {
        options = options.with_require_capture_origin(false);
    }
    if let Some(filter) = required_filter {
        options = options.with_required_filter(filter);
    }
    if !tsa_anchors.is_empty() {
        options = options.with_tsa_trust_anchors(tsa_anchors);
    }
    if !camera_allowlist.is_empty() {
        options = options.with_camera_signer_allowlist(camera_allowlist);
    }
    match verify_provenance_with_options(
        &proof_bytes,
        &stmt_json,
        &edited_bytes,
        &claim_bytes,
        trust_pem.as_deref(),
        options,
    ) {
        Ok(outcome) => {
            let report = outcome.report();
            println!("mode: {}", report.mode.name());
            println!("edit: {}", report.edit_description);
            if let Some(filter) = report.resize_filter {
                println!("resize filter: {}", filter.as_str());
            }
            println!("published blocks: {}", report.published_blocks);
            if report.box_digests.is_empty() {
                println!("digest (sha256): {}", hex(&report.digest));
            } else {
                let boxes: Vec<String> = report
                    .boxes
                    .iter()
                    .map(|(s, l)| format!("{s}:{l}"))
                    .collect();
                println!("boxes: {}", boxes.join(","));
                for (bi, bd) in report.box_digests.iter().enumerate() {
                    println!("box_digest[{bi}] (sha256): {}", hex(bd));
                }
            }
            let excl: Vec<String> = report
                .exclusions
                .iter()
                .map(|(s, l)| format!("{s}:{l}"))
                .collect();
            println!("exclusions: {}", excl.join(","));

            match &report.claim.assertion_hash {
                AssertionHashStatus::Valid { alg, uri } => {
                    println!("assertion hash: valid ({alg}, {uri})");
                }
                other => println!("assertion hash: {other:?}"),
            }
            if let Some(ref dst) = report.claim.view.digital_source_type {
                println!("digital source type: {dst}");
            }
            if !report.claim.view.actions.is_empty() {
                let acts: Vec<&str> = report
                    .claim
                    .view
                    .actions
                    .iter()
                    .map(|a| a.action.as_str())
                    .collect();
                println!("actions: {}", acts.join(", "));
            }
            match &report.claim.signature {
                SignatureStatus::Valid { alg } => {
                    println!("cose signature: valid ({})", alg.name());
                }
                other => println!("cose signature: {other:?}"),
            }
            match &report.claim.chain {
                ChainStatus::Valid { length } => {
                    println!("cert chain: valid ({length} certs)");
                }
                other => println!("cert chain: {other:?}"),
            }
            match &report.claim.trust_anchor {
                TrustAnchorStatus::NotChecked => {
                    println!("trust anchor: chain not anchored (no trust anchors supplied; accepted via --allow-untrusted)");
                }
                TrustAnchorStatus::Anchored { anchor_subject } => {
                    println!("trust anchor: anchored ({anchor_subject})");
                }
                TrustAnchorStatus::Untrusted { reason } => {
                    println!("trust anchor: untrusted ({reason})");
                }
            }
            match &report.claim.leaf_validity {
                TimeStatus::ValidAtTimestamp {
                    source, timestamp, ..
                } => {
                    println!("leaf validity: valid at verified {source} timestamp {timestamp}");
                }
                TimeStatus::ValidAtVerificationTime {
                    verification_time, ..
                } => {
                    println!("leaf validity: valid at verification time {verification_time}");
                }
                TimeStatus::NotChecked { reason } => {
                    println!("leaf validity: time not checked ({reason})");
                }
                TimeStatus::OutsideValidity {
                    source, timestamp, ..
                } => {
                    println!("leaf validity: outside validity at {source} time {timestamp}");
                }
                TimeStatus::InvalidTimestamp { source, reason } => {
                    println!("leaf validity: invalid {source} timestamp ({reason})");
                }
            }
            println!(
                "verify total (setup included): {:.3} s",
                t.elapsed().as_secs_f64()
            );
            match outcome {
                ProvenanceOutcome::Trusted(_) => {
                    println!("trust status: trusted");
                    println!("accepted (trusted)");
                }
                ProvenanceOutcome::CryptographicallyValidUntrusted(_) => {
                    println!("trust status: cryptographically valid, trust not established");
                    println!("accepted (cryptographically valid, trust not established)");
                }
            }
        }
        Err(e) => fail(format!("REJECTED: {e}")),
    }
}
