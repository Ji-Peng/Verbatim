//! `entropy-projection <mcus> <destuffed-bytes> [4:2:2]`: row counts and committed bits of the
//! entropy circuit for a file of that shape, without building or proving it.

use verbatim_entropy::circuit::{Breakdown, Counts, Statement};
use verbatim_entropy::gates::Gates;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mcus: usize = args[0].parse().expect("mcus");
    let n_bytes: usize = args[1].parse().expect("bytes");
    let components = if args.get(2).is_some_and(|a| a == "4:2:2") { vec![0, 0, 1, 2] } else { vec![0, 0, 0, 0, 1, 2] };
    let gates = Gates::new(&components);
    let st = Statement { components: components.clone(), mcu_count: mcus, n_bytes };
    let c = Counts::new(&st, &gates);
    let b = Breakdown::new(&gates, &c);
    println!("{c:?}");
    println!("token ports {}, stream ports {}", c.token_slots, 128 * c.words);
    let per = |x: usize| x as f64 / mcus as f64;
    for (name, x) in [("mcu rows", b.mcu), ("stream rows", b.stream), ("tail row", b.tail)] {
        println!("{name:<28} {x:>14} ({:>9.0} per MCU)", per(x));
    }
    let total = b.total();
    println!("total {total} ({:.3e}, {:.0} per MCU), committed 2^{}", total as f64, per(total),
        (total.div_ceil(128) * 128).next_power_of_two().trailing_zeros().max(22));
}
