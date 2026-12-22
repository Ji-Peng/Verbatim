//! `verify-claim <original.jpg> (--trust anchors.pem | --allow-untrusted) [--tsa-trust tsa-anchors.pem] [--allow-non-capture]`
//!
//! Validates only the C2PA public claim of a camera JPEG under the same claim policy that
//! `verify-provenance` applies before it checks an edit proof: assertion hashes, COSE signature,
//! X.509 chain constraints (including the C2PA leaf EKU), anchoring to the supplied trust list,
//! certificate validity at a verified RFC 3161 time (or now), and, by default, the strict
//! capture-only origin policy on `c2pa.actions` / `digitalSourceType`. No proof is needed, so a
//! trust list can be checked on a whole corpus cheaply. Prints one `key: value` line per check
//! and a final `verdict:` line; exits 0 iff the claim passes the policy.

use verbatim_c2pa::{
    AssertionHashStatus, ChainStatus, ClaimVerifyOptions, PublicClaim, SignatureStatus,
    TimeStatus, TrustAnchorStatus, VerifyOptions, claim_policy_rejection, load_trust_anchors_pem,
    verify_public_claim_with_options,
};

const USAGE: &str = "usage: verify-claim <original.jpg> (--trust anchors.pem | --allow-untrusted) [--tsa-trust tsa-anchors.pem] [--allow-non-capture]";

fn fail(msg: String) -> ! {
    eprintln!("verify-claim: {msg}");
    std::process::exit(2);
}

fn load(p: &str, what: &str) -> Vec<x509_cert::Certificate> {
    let pem = std::fs::read(p).unwrap_or_else(|e| fail(format!("read {p}: {e}")));
    let certs = load_trust_anchors_pem(&pem).unwrap_or_else(|e| fail(format!("load {what} {p}: {e}")));
    if certs.is_empty() {
        fail(format!("{what} {p}: PEM contains no certificates"));
    }
    certs
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut jpeg_path: Option<String> = None;
    let mut trust: Vec<x509_cert::Certificate> = Vec::new();
    let mut tsa: Vec<x509_cert::Certificate> = Vec::new();
    let mut allow_untrusted = false;
    let mut allow_non_capture = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--trust" | "--tsa-trust" => {
                i += 1;
                let p = args.get(i).unwrap_or_else(|| fail(format!("{a} needs a path\n{USAGE}")));
                if a == "--trust" {
                    trust = load(p, a);
                } else {
                    tsa = load(p, a);
                }
            }
            "--allow-untrusted" => allow_untrusted = true,
            "--allow-non-capture" => allow_non_capture = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            s if s.starts_with("--") => fail(format!("unknown flag {s}\n{USAGE}")),
            s if jpeg_path.is_none() => jpeg_path = Some(s.to_string()),
            _ => fail(USAGE.into()),
        }
        i += 1;
    }
    let Some(jpeg_path) = jpeg_path else { fail(USAGE.into()) };
    if allow_untrusted && !trust.is_empty() {
        fail(format!("--trust and --allow-untrusted cannot be combined\n{USAGE}"));
    }
    let jpeg = std::fs::read(&jpeg_path).unwrap_or_else(|e| fail(format!("read {jpeg_path}: {e}")));
    let claim = match PublicClaim::from_jpeg(&jpeg) {
        Ok(c) => c,
        Err(e) => {
            println!("verdict: REJECT (claim extraction: {e})");
            std::process::exit(1);
        }
    };
    let mut policy = if allow_untrusted { VerifyOptions::allow_untrusted() } else { VerifyOptions::strict() };
    if allow_non_capture {
        policy = policy.with_require_capture_origin(false);
    }
    println!(
        "policy: trust {} anchors, tsa {} anchors, capture-only {}",
        trust.len(),
        tsa.len(),
        policy.require_capture_origin
    );
    let opts = ClaimVerifyOptions { tsa_trust_anchors: tsa, ..ClaimVerifyOptions::default() };
    let cv = match verify_public_claim_with_options(&claim, &trust, &opts) {
        Ok(cv) => cv,
        Err(e) => {
            println!("verdict: REJECT (claim verification: {e})");
            std::process::exit(1);
        }
    };
    if let Some(g) = &cv.details.claim_generator {
        println!("claim generator: {g}");
    }
    if let Some(s) = cv.details.cert_subjects.first() {
        println!("signer: {s}");
    }
    if let Some(s) = cv.details.cert_issuers.last() {
        println!("chain top issuer: {s}");
    }
    match &cv.assertion_hash {
        AssertionHashStatus::Valid { alg, .. } => println!("assertion hash: valid ({alg})"),
        o => println!("assertion hash: {o:?}"),
    }
    match &cv.signature {
        SignatureStatus::Valid { alg } => println!("cose signature: valid ({})", alg.name()),
        o => println!("cose signature: {o:?}"),
    }
    match &cv.chain {
        ChainStatus::Valid { length } => println!("cert chain: valid ({length} certs)"),
        o => println!("cert chain: {o:?}"),
    }
    match &cv.trust_anchor {
        TrustAnchorStatus::NotChecked => println!("trust anchor: not checked"),
        TrustAnchorStatus::Anchored { anchor_subject } => println!("trust anchor: anchored ({anchor_subject})"),
        TrustAnchorStatus::Untrusted { reason } => println!("trust anchor: untrusted ({reason})"),
    }
    match &cv.leaf_validity {
        TimeStatus::ValidAtTimestamp { source, timestamp, .. } => {
            println!("validity: valid at verified {source} time {timestamp}")
        }
        TimeStatus::ValidAtVerificationTime { verification_time, .. } => {
            println!("validity: valid at verification time {verification_time}")
        }
        o => println!("validity: {o:?}"),
    }
    if let Some(d) = &cv.view.digital_source_type {
        println!("digital source type: {d}");
    }
    let acts: Vec<&str> = cv.view.actions.iter().map(|a| a.action.as_str()).collect();
    if !acts.is_empty() {
        println!("actions: {}", acts.join(", "));
    }
    match claim_policy_rejection(&cv, &policy) {
        None => println!("verdict: PASS"),
        Some(r) => {
            println!("verdict: REJECT ({r})");
            std::process::exit(1);
        }
    }
}
