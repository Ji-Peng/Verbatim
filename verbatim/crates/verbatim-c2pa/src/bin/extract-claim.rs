//! `extract-claim <original.jpg> <out.c2pa-claim>`
//!
//! Extracts the active C2PA manifest's public-claim data (claim CBOR bytes, COSE_Sign1 bytes,
//! and `c2pa.hash.data` superbox content bytes — nothing else) from a camera JPEG and writes
//! it as a compact CBOR `.c2pa-claim` file.

use verbatim_c2pa::{
    HardBindingKind, PublicClaim, resolve_jpeg_boxes, verify_public_claim,
};

fn fail(msg: String) -> ! {
    eprintln!("extract-claim: {msg}");
    std::process::exit(1);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [in_path, out_path] = &args[..] else {
        fail("usage: extract-claim <original.jpg> <out.c2pa-claim>".into());
    };

    let jpeg = std::fs::read(in_path).unwrap_or_else(|e| fail(format!("read {in_path}: {e}")));
    let claim = PublicClaim::from_jpeg(&jpeg).unwrap_or_else(|e| fail(e.to_string()));
    let cbor = claim.to_cbor().unwrap_or_else(|e| fail(e.to_string()));
    std::fs::write(out_path, &cbor).unwrap_or_else(|e| fail(format!("write {out_path}: {e}")));

    match verify_public_claim(&claim, &[]) {
        Ok(cv) => {
            println!(
                "extracted: {out_path} ({} B; claim {} B, signature {} B, assertion {} B)",
                cbor.len(),
                claim.claim_cbor.len(),
                claim.cose_sign1.len(),
                claim.hard_binding_assertion.len(),
            );
            if cv.binding.kind == HardBindingKind::Boxes {
                let parsed = cv.binding.boxes.as_ref().unwrap();
                match resolve_jpeg_boxes(&jpeg, parsed) {
                    Ok(res) => {
                        let boxes_str: Vec<String> = res
                            .primary_boxes
                            .iter()
                            .map(|(s, l)| format!("{s}:{l}"))
                            .collect();
                        let excl_str: Vec<String> = res
                            .primary_exclusions
                            .iter()
                            .map(|(s, l)| format!("{s}:{l}"))
                            .collect();
                        println!("binding: c2pa.hash.boxes ({} total boxes)", res.entries.len());
                        println!("boxes: {}", boxes_str.join(","));
                        println!("exclusions: {}", excl_str.join(","));
                        if res.primary_end < jpeg.len() {
                            println!("covered range: 0..{}", res.primary_end);
                        }
                        for (bi, ((s, l), bd)) in res
                            .primary_boxes
                            .iter()
                            .zip(res.primary_box_digests.iter())
                            .enumerate()
                        {
                            println!("primary_box[{bi}] ({s}:{l}): {}", hex(bd));
                        }
                        match res.verify_all_digests() {
                            Ok(n) => println!("box hashes: {n}/{n} non-excluded boxes matched"),
                            Err(e) => println!("box hash warning: {e}"),
                        }
                    }
                    Err(e) => println!("box resolution warning: {e}"),
                }
            } else {
                let excl_str: Vec<String> = cv
                    .binding
                    .exclusions
                    .iter()
                    .map(|(s, l)| format!("{s}:{l}"))
                    .collect();
                println!("asset hash ({}): {}", cv.binding.alg, hex(&cv.binding.hash));
                println!("exclusions: {}", excl_str.join(","));
                if let Some(primary_end) = cv.binding.covered_len {
                    println!("covered range: 0..{primary_end}");
                }
            }
            if let Some(ref dst) = cv.view.digital_source_type {
                println!("digital source type: {dst}");
            }
            if !cv.view.actions.is_empty() {
                let acts: Vec<&str> = cv.view.actions.iter().map(|a| a.action.as_str()).collect();
                println!("actions: {}", acts.join(", "));
            }
            if !cv.is_cryptographically_valid() {
                println!(
                    "claim warning: assertion_hash={:?}, signature={:?}, chain={:?}, leaf_validity={:?}",
                    cv.assertion_hash, cv.signature, cv.chain, cv.leaf_validity
                );
            }
        }
        Err(e) => {
            println!("extracted: {out_path} ({} B; note: {e})", cbor.len());
        }
    }
}
