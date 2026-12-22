//! Tests for statement-recorded `nu`, pre-setup `nu` validation, legacy-statement rejection,
//! `prove-edit --repeat`, and `verify-edit` separate setup/verify timing output.
//!
//! Run with `--release -j 4 -p verbatim-jpeg --test it nu_and_cli::`.

use std::process::Command;
use std::time::Instant;

use verbatim_jpeg::circuit::Layout;
use verbatim_jpeg::{
    CropRect, Edit, EditStatement, MAX_NU, MIN_NU, ProofMode, PublicHeader, StatementFile, nu_bounds, validate_nu,
};
use crate::common::{tmp, fresh_tmp, python, example_bin, run, app1_excl};

/// Small 4:2:0 baseline JPEG from Pillow with an EXIF APP1 segment and trailing bytes.
fn pillow_jpeg(w: u32, h: u32, quality: u32, exif: usize, trailing: usize) -> Vec<u8> {
    let out = fresh_tmp(&format!("nucli_{w}x{h}_q{quality}_e{exif}_t{trailing}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, exif, trailing, out = [int(a) for a in sys.argv[1:6]] + [sys.argv[6]]
random.seed(7)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.25 else 0
        if x % 13 == 0:
            n += 70
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
kw = {}
if exif:
    kw['exif'] = b'Exif\x00\x00' + bytes(i % 251 for i in range(exif - 6))
img.save(out, 'JPEG', quality=q, subsampling=2, optimize=False, **kw)
if trailing:
    open(out, 'ab').write(bytes((i * 37 + 11) % 256 for i in range(trailing)))
"#;
    let mut args: Vec<String> = [w, h, quality, exif as u32, trailing as u32].map(|v| v.to_string()).to_vec();
    args.push(out.to_string_lossy().into_owned());
    python(script, &args);
    std::fs::read(&out).expect("read generated JPEG")
}

fn parse_seconds(stdout: &str, prefix: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing line `{prefix}` in output:\n{stdout}"));
    let rest = line.strip_prefix(prefix).unwrap().trim();
    let num = rest.strip_suffix(" s").unwrap_or_else(|| panic!("expected ` s` suffix on line: {line}"));
    let v: f64 = num.parse().unwrap_or_else(|e| panic!("bad seconds `{num}` in `{line}`: {e}"));
    assert!(v.is_finite() && v >= 0.0, "non-finite or negative time in `{line}`");
    v
}

fn parse_reported_nu(stdout: &str) -> usize {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("nu: "))
        .unwrap_or_else(|| panic!("missing `nu: ` line in output:\n{stdout}"));
    line.strip_prefix("nu: ")
        .unwrap()
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|e| panic!("bad nu line `{line}`: {e}"))
}

#[test]
fn nu_validation_rejects_out_of_range_before_setup() {
    let _slot = crate::common::test_slot();
    let file = pillow_jpeg(64, 64, 75, 520, 37);
    let excl = [app1_excl(&file)];
    let header = PublicHeader::from_file(&file, &excl).unwrap();
    let params = header.check().unwrap();
    let crop = Edit::crop(CropRect { x: 0, y: 0, w: 32, h: 32 });
    let resize = Edit::resize(2);

    for edit in [&crop, &resize] {
        let plan = edit.plan(&params).unwrap();
        let layout = Layout::new(&header, &params, plan);

        let (clear_min, clear_max) = nu_bounds(&layout, ProofMode::default()).unwrap();
        assert_eq!(clear_min, MIN_NU);
        let (zk_min, zk_max) = nu_bounds(&layout, ProofMode::ZeroKnowledge).unwrap();
        assert_eq!(zk_min, 9);

        // Below planner/prover minimum in clear mode.
        for bad in [0usize, 1, 3, 6] {
            let err = validate_nu(&layout, ProofMode::default(), bad).unwrap_err();
            assert!(err.contains("below minimum"), "unexpected error for clear nu={bad}: {err}");
            let stmt = EditStatement { header: header.clone(), edit: edit.clone(), nu: Some(bad) };
            assert!(stmt.setup_mode(ProofMode::default()).is_err());
        }

        // Below ZK mask-table minimum (512 rows -> nu >= 9).
        for bad in [0usize, 6, 7, 8] {
            let err = validate_nu(&layout, ProofMode::ZeroKnowledge, bad).unwrap_err();
            assert!(err.contains("nu ="), "unexpected error for zk nu={bad}: {err}");
            let stmt = EditStatement { header: header.clone(), edit: edit.clone(), nu: Some(bad) };
            assert!(stmt.setup_mode(ProofMode::ZeroKnowledge).is_err());
        }

        // Above per-statement upper bound and above hard cap MAX_NU (must reject quickly,
        // before compiling any per-file gates or allocating circuit memory).
        let mut altered_header = header.clone();
        if edit.resize.is_some() {
            // Mutate a DQT byte so resize gates would not hit any cache if setup ran.
            let dqt = altered_header.segments.iter_mut().find(|s| s.marker == 0xDB).unwrap();
            dqt.payload.as_mut().unwrap()[5] = 42;
        }
        for (mode, bad_list) in [
            (ProofMode::default(), vec![clear_max + 1, MAX_NU + 1, 64, usize::MAX]),
            (ProofMode::ZeroKnowledge, vec![zk_max + 1, MAX_NU + 1, 64, usize::MAX]),
        ] {
            for bad in bad_list {
                let stmt = EditStatement { header: altered_header.clone(), edit: edit.clone(), nu: Some(bad) };
                let t0 = Instant::now();
                let err = stmt.setup_mode(mode).err().expect("out-of-range nu accepted");
                let elapsed = t0.elapsed();
                assert!(err.contains("exceeds"), "unexpected error for nu={bad}: {err}");
                assert!(
                    elapsed.as_secs_f64() < 0.25,
                    "out-of-range nu={bad} took {:.3}s (should reject before setup)",
                    elapsed.as_secs_f64()
                );
            }
        }
    }

    // Slot-budget floor: a large synthetic header with tiny nu = 7 must be rejected before setup.
    {
        let mut big = header.clone();
        let big_ecs = 20_000_000usize;
        big.eoi = big.sos_end() + big_ecs;
        big.file_len = big.eoi + 2;
        big.n_destuffed = big_ecs;
        let stmt = EditStatement { header: big, edit: crop.clone(), nu: Some(MIN_NU) };
        let t0 = Instant::now();
        let err = stmt.setup_mode(ProofMode::default()).err().expect("slot-exploding nu accepted");
        assert!(err.contains("registry slots"), "unexpected error: {err}");
        assert!(t0.elapsed().as_secs_f64() < 0.25, "slot-budget rejection should happen before setup");
    }

    // Legacy statement JSON without `nu` must fail clearly at decode time.
    {
        let sf = StatementFile::with_nu(
            ProofMode::default(),
            &EditStatement { header: header.clone(), edit: crop.clone(), nu: Some(MIN_NU) },
            MIN_NU,
            &[0xAB; 32],
        );
        let mut val: serde_json::Value = serde_json::from_str(&sf.to_json()).unwrap();
        assert!(val.as_object_mut().unwrap().remove("nu").is_some());
        let legacy_json = serde_json::to_string(&val).unwrap();
        let err = StatementFile::from_json(&legacy_json).unwrap_err();
        assert!(err.contains("nu"), "expected message mentioning `nu`, got: {err}");

        // And `verify-edit` rejects the legacy JSON before setup.
        let legacy_path = tmp("nucli_legacy.json");
        let dummy_proof = tmp("nucli_dummy.proof");
        let dummy_jpg = tmp("nucli_dummy.jpg");
        std::fs::write(&legacy_path, &legacy_json).unwrap();
        std::fs::write(&dummy_proof, b"not-even-a-proof").unwrap();
        std::fs::write(&dummy_jpg, &file).unwrap();
        let (ok, _, stderr) = run(
            "verify-edit",
            &[dummy_proof.to_str().unwrap(), legacy_path.to_str().unwrap(), dummy_jpg.to_str().unwrap(), "--mode", "fast"],
        );
        assert!(!ok, "verify-edit accepted legacy statement without nu");
        assert!(stderr.contains("nu"), "unexpected stderr: {stderr}");
    }

    // Prover CLIs reject out-of-range `--nu` cleanly before setup.
    {
        let src = tmp("nucli_bad_nu.jpg");
        std::fs::write(&src, &file).unwrap();
        let s = src.to_str().unwrap();
        for (bin, args) in [
            ("prove-edit", vec![s, "--crop", "0,0,32,32", "--nu", "6"]),
            ("prove-edit", vec![s, "--crop", "0,0,32,32", "--zk", "--nu", "8"]),
            ("prove-edit", vec![s, "--crop", "0,0,32,32", "--nu", "25"]),
            ("prove-crop", vec![s, "--crop", "0,0,32,32", "--nu", "6"]),
        ] {
            let t0 = Instant::now();
            let (ok, _, stderr) = run(bin, &args);
            assert!(!ok, "{bin} {args:?} accepted out-of-range nu");
            assert!(stderr.contains("nu ="), "{bin} {args:?} unexpected stderr: {stderr}");
            assert!(t0.elapsed().as_secs_f64() < 1.0, "{bin} {args:?} did not reject before setup");
        }
    }
}

#[test]
fn overridden_nu_crop_and_downscale_round_trip_and_tamper() {
    let _slot = crate::common::test_slot();
    // 128x64 (32 MCUs, multiple of 32): small and fast, with stream_words > 128 so clear mode
    // plans nu = 8 (allowing a downward multi-slot override nu = 7) and ZK mode plans nu = 9
    // (allowing an upward override nu = 10).
    let file = pillow_jpeg(128, 64, 75, 520, 100);
    let excl = app1_excl(&file);
    let excl_arg = format!("{}:{}", excl.0, excl.1);
    let src = tmp("nucli_128x64.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();

    for (edit_name, edit_args) in [
        ("crop", vec!["--crop", "16,16,64,32"]),
        ("resize", vec!["--resize", "2"]),
    ] {
        for (mode_name, mode_args, is_zk) in [
            ("clear", vec!["--profile", "fast"], false),
            ("zk", vec!["--zk"], true),
        ] {
            // Query the planner's nu via `--no-prove` (fast, no proving).
            let mut probe = vec![s, "--exclude", &excl_arg, "--no-prove"];
            probe.extend_from_slice(&edit_args);
            probe.extend_from_slice(&mode_args);
            let (ok, probe_out, probe_err) = run("prove-edit", &probe);
            assert!(ok, "{edit_name}/{mode_name} --no-prove failed: {probe_err}");
            let planned_nu = parse_reported_nu(&probe_out);
            let override_nu = if !is_zk && planned_nu > MIN_NU { planned_nu - 1 } else { planned_nu + 1 };
            assert_ne!(override_nu, planned_nu);
            let override_str = override_nu.to_string();

            let tag = format!("{edit_name}_{mode_name}_nu{override_nu}");
            let proof_p = tmp(&format!("nucli_{tag}.proof"));
            let out_p = tmp(&format!("nucli_{tag}.jpg"));
            let (p_, e_) = (proof_p.to_str().unwrap(), out_p.to_str().unwrap());
            let stmt_p = format!("{p_}.json");

            let mut args = vec![s, "--exclude", &excl_arg, "--nu", &override_str, "--proof-out", p_, "--out", e_];
            args.extend_from_slice(&edit_args);
            args.extend_from_slice(&mode_args);
            let (ok, stdout, stderr) = run("prove-edit", &args);
            assert!(ok, "{tag}: prove-edit failed: {stdout}\n{stderr}");
            assert!(stdout.contains("(accepted)"), "{tag}: prover self-check not accepted");
            assert_eq!(parse_reported_nu(&stdout), override_nu, "{tag}: prover did not use overridden nu");

            let sf = StatementFile::from_json(&std::fs::read_to_string(&stmt_p).unwrap()).unwrap();
            assert_eq!(sf.nu, override_nu, "{tag}: statement file did not record overridden nu");

            // Standalone verifier requires explicit `--mode` and rejects clear downgrades under `--mode zk`.
            let (ok_omitted, _, omitted_err) = run("verify-edit", &[p_, &stmt_p, e_]);
            assert!(
                !ok_omitted && omitted_err.contains("missing required --mode"),
                "{tag}: verify-edit must reject when --mode is omitted: {omitted_err}"
            );
            let verify_mode_args: &[&str] = if is_zk {
                &["--mode", "zk"]
            } else {
                let (ok_dg, _, dg_err) = run("verify-edit", &[p_, &stmt_p, e_, "--mode", "zk"]);
                assert!(
                    !ok_dg && dg_err.contains("proof mode mismatch"),
                    "{tag}: verify-edit --mode zk must reject clear proof: {dg_err}"
                );
                &["--mode", "fast"]
            };

            let mut v_args = vec![p_, &stmt_p, e_];
            v_args.extend_from_slice(verify_mode_args);
            let (ok, v_out, v_err) = run("verify-edit", &v_args);
            assert!(ok, "{tag}: verify-edit rejected overridden-nu proof: {v_out}\n{v_err}");
            assert!(v_out.lines().any(|l| l == "accepted"), "{tag}: missing `accepted` line:\n{v_out}");
            assert_eq!(parse_reported_nu(&v_out), override_nu, "{tag}: verify-edit printed wrong nu");
            let setup_s = parse_seconds(&v_out, "setup:");
            let verify_s = parse_seconds(&v_out, "verify:");
            let total_s = parse_seconds(&v_out, "verify (setup included):");
            assert!(
                setup_s + verify_s <= total_s + 0.05,
                "{tag}: setup ({setup_s:.3}s) + verify ({verify_s:.3}s) exceeds total ({total_s:.3}s)"
            );
            eprintln!(
                "{tag}: planned nu={planned_nu}, overridden nu={override_nu} -> verify-edit accepted (setup {setup_s:.3}s, verify {verify_s:.3}s, total {total_s:.3}s)"
            );

            // Tampered recorded `nu`: altered to another valid in-range nu (the planned one) must fail.
            let mut altered = sf.clone();
            altered.nu = planned_nu;
            let bad_stmt_p = tmp(&format!("nucli_{tag}_altered.json"));
            std::fs::write(&bad_stmt_p, altered.to_json()).unwrap();
            let mut bad_args = vec![p_, bad_stmt_p.to_str().unwrap(), e_];
            bad_args.extend_from_slice(verify_mode_args);
            let (ok, _, bad_err) = run("verify-edit", &bad_args);
            assert!(!ok, "{tag}: verify-edit accepted bundle with altered nu ({override_nu} -> {planned_nu})");
            assert!(bad_err.contains("REJECTED:"), "{tag}: unexpected stderr for altered nu: {bad_err}");

            // Tampered recorded `nu`: altered to an out-of-range value must fail before setup.
            let mut oor = sf.clone();
            oor.nu = if is_zk { 8 } else { 6 };
            let oor_stmt_p = tmp(&format!("nucli_{tag}_oor.json"));
            std::fs::write(&oor_stmt_p, oor.to_json()).unwrap();
            let mut oor_args = vec![p_, oor_stmt_p.to_str().unwrap(), e_];
            oor_args.extend_from_slice(verify_mode_args);
            let (ok, _, oor_err) = run("verify-edit", &oor_args);
            assert!(!ok, "{tag}: verify-edit accepted out-of-range nu {}", oor.nu);
            assert!(oor_err.contains("REJECTED:") && oor_err.contains("nu ="), "{tag}: unexpected stderr: {oor_err}");
        }
    }

    // Clear proof without `--nu` is byte-identical to clear proof with explicit `--nu <planned>`,
    // and `prove-crop --nu <override> --proof-out` round-trips through `verify-edit`.
    {
        let p_default = tmp("nucli_clear_default.proof");
        let p_explicit = tmp("nucli_clear_explicit.proof");
        let o_default = tmp("nucli_clear_default.jpg");
        let o_explicit = tmp("nucli_clear_explicit.jpg");
        let (ok, out1, err1) = run(
            "prove-edit",
            &[s, "--exclude", &excl_arg, "--crop", "16,16,64,32", "--proof-out", p_default.to_str().unwrap(), "--out", o_default.to_str().unwrap()],
        );
        assert!(ok, "prove-edit default failed: {err1}");
        let planned = parse_reported_nu(&out1);
        let planned_s = planned.to_string();
        let (ok, _, err2) = run(
            "prove-edit",
            &[s, "--exclude", &excl_arg, "--crop", "16,16,64,32", "--nu", &planned_s, "--proof-out", p_explicit.to_str().unwrap(), "--out", o_explicit.to_str().unwrap()],
        );
        assert!(ok, "prove-edit explicit planned nu failed: {err2}");
        assert_eq!(
            std::fs::read(&p_default).unwrap(),
            std::fs::read(&p_explicit).unwrap(),
            "clear proof without --nu differs from clear proof with explicit planned --nu"
        );

        let ov = if planned > MIN_NU { planned - 1 } else { planned + 1 };
        let ov_s = ov.to_string();
        let pc = tmp("nucli_provecrop_ov.proof");
        let oc = tmp("nucli_provecrop_ov.jpg");
        let (ok, _, err3) = run(
            "prove-crop",
            &[s, "--exclude", &excl_arg, "--crop", "16,16,64,32", "--nu", &ov_s, "--proof-out", pc.to_str().unwrap(), "--out", oc.to_str().unwrap()],
        );
        assert!(ok, "prove-crop --nu {ov} failed: {err3}");
        let sc = format!("{}.json", pc.to_str().unwrap());
        let (ok, _, err4) = run(
            "verify-edit",
            &[pc.to_str().unwrap(), &sc, oc.to_str().unwrap(), "--mode", "fast"],
        );
        assert!(ok, "verify-edit rejected prove-crop --nu {ov}: {err4}");
    }
}

#[test]
fn prove_edit_repeat_clear_and_zk() {
    let _slot = crate::common::test_slot();
    let file = pillow_jpeg(64, 48, 75, 520, 37);
    let src = tmp("nucli_repeat_64x48.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();

    // Clear mode: 2 proofs (1 cold, 1 warm; tool asserts byte-identity across repeats).
    let out_clear = tmp("nucli_repeat_clear.jpg");
    let (ok, stdout, stderr) = run(
        "prove-edit",
        &[s, "--crop", "16,16,32,16", "--repeat", "2", "--out", out_clear.to_str().unwrap()],
    );
    assert!(ok, "prove-edit --repeat 2 (clear) failed: {stdout}\n{stderr}");
    let _ = parse_seconds(&stdout, "prove:");
    let warm_line = stdout
        .lines()
        .find(|l| l.starts_with("prove warm: "))
        .unwrap_or_else(|| panic!("missing `prove warm:` line in:\n{stdout}"));
    assert!(warm_line.contains("(best of 1: "), "unexpected warm line: {warm_line}");
    assert!(stdout.contains("(accepted)"));

    // Zero-knowledge mode: 3 proofs (1 cold, 2 warm; tool draws fresh randomness and asserts all
    // proofs differ).
    let out_zk = tmp("nucli_repeat_zk.jpg");
    let (ok, stdout, stderr) = run(
        "prove-edit",
        &[s, "--crop", "16,16,32,16", "--zk", "--repeat", "3", "--out", out_zk.to_str().unwrap()],
    );
    assert!(ok, "prove-edit --zk --repeat 3 failed: {stdout}\n{stderr}");
    let _ = parse_seconds(&stdout, "prove:");
    let warm_line = stdout
        .lines()
        .find(|l| l.starts_with("prove warm: "))
        .unwrap_or_else(|| panic!("missing `prove warm:` line in:\n{stdout}"));
    assert!(warm_line.contains("(best of 2: "), "unexpected warm line: {warm_line}");
    assert!(stdout.contains("(accepted)"));

    // Invalid `--repeat 0` rejected cleanly.
    let (ok, _, stderr) = run("prove-edit", &[s, "--crop", "16,16,32,16", "--repeat", "0"]);
    assert!(!ok, "prove-edit accepted --repeat 0");
    assert!(stderr.contains("bad --repeat"), "unexpected stderr: {stderr}");
}

#[test]
fn prove_edit_prof_hook_is_opt_in_and_preserves_stdout_and_proof_bytes() {
    let _slot = crate::common::test_slot();
    let file = pillow_jpeg(64, 48, 75, 520, 37);
    let src = fresh_tmp("nucli_prof_64x48.jpg");
    std::fs::write(&src, &file).unwrap();
    let s = src.to_str().unwrap();

    let keys = |out: &str| -> Vec<String> {
        out.lines()
            .map(|l| l.split(':').next().unwrap_or(l).to_string())
            .collect()
    };

    let clear_needles = |prefix: &str| -> Vec<String> {
        vec![
            format!("[{prefix}] pre-prove phases:"),
            format!("[{prefix}] resident set before the proof:"),
            "[prof t=".into(),
            "[prove_union] witgen".into(),
            "[prove_union] commit:".into(),
            "[prove_union]   zerocheck:".into(),
            "[prove_union]   lincheck:".into(),
            "boolean branch total:".into(),
            "[wiring] product GKR".into(),
            "[wiring] bit bus".into(),
            "wiring branch total".into(),
            "[prove_union] fork-join (boolean".into(),
            "[open_merged] merged sumcheck".into(),
            "(multipoint assist".into(),
            "critical:".into(),
            "[lig-prove-f256] total".into(),
            "[prove_union] transcript PoW grinding".into(),
            format!("[{prefix}] serialize proof ("),
            "[prof-rss]".into(),
        ]
    };

    let zk_needles = |prefix: &str| -> Vec<String> {
        vec![
            format!("[{prefix}] pre-prove phases:"),
            format!("[{prefix}] resident set before the proof:"),
            "[prof t=".into(),
            "[prove_union] witgen".into(),
            "[prove_union] commit (masked):".into(),
            "[prove_union]   zerocheck:".into(),
            "[prove_union]   lincheck:".into(),
            "boolean branch total:".into(),
            "[wiring-dual] product GKR".into(),
            "[wiring-dual] bit bus:".into(),
            "[bus-prof extract Send]".into(),
            "[bus-prof extract Recv]".into(),
            "selected_rows=".into(),
            "words_read=".into(),
            "lut_lookups=".into(),
            "clmuls=".into(),
            "[gkr-prof bit-bus] layer k=".into(),
            "live_len=".into(),
            "busy_threads=".into(),
            "wiring branch total".into(),
            "[prove_union] fork-join (boolean".into(),
            "[open_merged] merged sumcheck".into(),
            "(multipoint assist".into(),
            "critical:".into(),
            "[lig-prove-zk] total".into(),
            "[prove_union] transcript PoW grinding".into(),
            format!("[{prefix}] serialize proof ("),
            "[prof-rss]".into(),
        ]
    };

    for (tag, bin, prefix, env_key, edit_args) in [
        ("resize_edit", "prove-edit", "prove_edit", "CROP_PROF", vec!["--resize", "2"]),
        ("crop_edit", "prove-edit", "prove_edit", "EDIT_PROF", vec!["--crop", "16,16,32,16"]),
        ("crop_cli", "prove-crop", "prove_crop", "CROP_PROF", vec!["--crop", "16,16,32,16"]),
    ] {
        // Clear mode: default stderr empty, profiled clear proof bytes bit-identical,
        // stdout structure preserved, and all sub-phase + fork-join lines emitted.
        let out_def = fresh_tmp(&format!("nucli_prof_{tag}_def.jpg"));
        let proof_def = fresh_tmp(&format!("nucli_prof_{tag}_def.proof"));
        let mut base_args: Vec<&str> = vec![s];
        base_args.extend_from_slice(&edit_args);
        let mut def_args = base_args.clone();
        def_args.extend_from_slice(&[
            "--out",
            out_def.to_str().unwrap(),
            "--proof-out",
            proof_def.to_str().unwrap(),
        ]);
        let (ok, stdout_def, stderr_def) = run(bin, &def_args);
        assert!(ok, "default {bin} ({tag}) failed: {stdout_def}\n{stderr_def}");
        assert!(stderr_def.is_empty(), "{tag}: default stderr must stay empty, got:\n{stderr_def}");

        let out_prof = fresh_tmp(&format!("nucli_prof_{tag}_on.jpg"));
        let proof_prof = fresh_tmp(&format!("nucli_prof_{tag}_on.proof"));
        let mut prof_args = base_args.clone();
        prof_args.extend_from_slice(&[
            "--out",
            out_prof.to_str().unwrap(),
            "--proof-out",
            proof_prof.to_str().unwrap(),
        ]);
        let run_prof = Command::new(example_bin(bin))
            .env(env_key, "1")
            .args(&prof_args)
            .output()
            .unwrap_or_else(|e| panic!("run {bin} with {env_key}=1: {e}"));
        let stdout_prof = String::from_utf8_lossy(&run_prof.stdout);
        let stderr_prof = String::from_utf8_lossy(&run_prof.stderr);
        assert!(
            run_prof.status.success(),
            "{env_key}=1 {bin} ({tag}) failed: {stdout_prof}\n{stderr_prof}"
        );
        assert_eq!(
            std::fs::read(&proof_def).unwrap(),
            std::fs::read(&proof_prof).unwrap(),
            "{tag}: {env_key}=1 changed clear proof bytes"
        );
        assert_eq!(keys(&stdout_def), keys(&stdout_prof), "{tag}: {env_key}=1 altered stdout structure");
        for needle in clear_needles(prefix) {
            assert!(
                stderr_prof.contains(&needle),
                "{tag} (clear): missing `{needle}` in profiled stderr:\n{stderr_prof}"
            );
        }
    }

    // Zero-knowledge crop paths (`prove-edit --crop --zk` and `prove-crop --crop --zk`):
    // default stderr empty, stdout structure preserved, and all ZK sub-phases emitted.
    for (tag, bin, prefix, env_key) in [
        ("crop_edit_zk", "prove-edit", "prove_edit", "EDIT_PROF"),
        ("crop_cli_zk", "prove-crop", "prove_crop", "CROP_PROF"),
    ] {
        let out_def = fresh_tmp(&format!("nucli_prof_{tag}_def.jpg"));
        let (ok, stdout_def, stderr_def) = run(
            bin,
            &[s, "--crop", "16,16,32,16", "--zk", "--out", out_def.to_str().unwrap()],
        );
        assert!(ok, "default {bin} ({tag}) failed: {stdout_def}\n{stderr_def}");
        assert!(stderr_def.is_empty(), "{tag}: default stderr must stay empty, got:\n{stderr_def}");

        let out_prof = fresh_tmp(&format!("nucli_prof_{tag}_on.jpg"));
        let run_prof = Command::new(example_bin(bin))
            .env(env_key, "1")
            .args([s, "--crop", "16,16,32,16", "--zk", "--out", out_prof.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("run {bin} --zk with {env_key}=1: {e}"));
        let stdout_prof = String::from_utf8_lossy(&run_prof.stdout);
        let stderr_prof = String::from_utf8_lossy(&run_prof.stderr);
        assert!(
            run_prof.status.success(),
            "{env_key}=1 {bin} ({tag}) failed: {stdout_prof}\n{stderr_prof}"
        );
        assert_eq!(keys(&stdout_def), keys(&stdout_prof), "{tag}: {env_key}=1 altered stdout structure");
        for needle in zk_needles(prefix) {
            assert!(
                stderr_prof.contains(&needle),
                "{tag} (zk): missing `{needle}` in profiled stderr:\n{stderr_prof}"
            );
        }
    }
}

#[test]
fn verify_edit_cli_requires_explicit_mode_and_warns_non_provenance() {
    let _slot = crate::common::test_slot();
    let file = pillow_jpeg(32, 32, 75, 0, 0);
    let src = tmp("ve_req_mode_src.jpg");
    let out_jpg = tmp("ve_req_mode_out.jpg");
    let proof_p = tmp("ve_req_mode.proof");
    std::fs::write(&src, &file).unwrap();
    let (s, o, p) = (
        src.to_str().unwrap(),
        out_jpg.to_str().unwrap(),
        proof_p.to_str().unwrap(),
    );
    let stmt_p = format!("{p}.json");

    let (ok, _, stderr) = run(
        "prove-edit",
        &[s, "--crop", "0,0,16,16", "--profile", "fast", "--out", o, "--proof-out", p],
    );
    assert!(ok, "prove-edit failed: {stderr}");

    // Invoking `verify-edit` without `--mode` must fail with an explicit missing `--mode` error.
    let (ok_no_mode, _, err_no_mode) = run("verify-edit", &[p, &stmt_p, o]);
    assert!(!ok_no_mode, "verify-edit must reject when --mode is omitted");
    assert!(
        err_no_mode.contains("missing required --mode"),
        "expected missing --mode error, got: {err_no_mode}"
    );

    // Invoking `verify-edit` with matching `--mode fast` succeeds and prints the non-provenance notice.
    let (ok_fast, out_fast, err_fast) = run("verify-edit", &[p, &stmt_p, o, "--mode", "fast"]);
    assert!(ok_fast, "verify-edit --mode fast failed: {err_fast}");
    assert!(
        out_fast.contains("edit proof only") && out_fast.contains("not provenance"),
        "verify-edit output must clearly state it checks edit proof only, not provenance:\n{out_fast}"
    );
    assert!(out_fast.lines().any(|l| l == "accepted"));
}
