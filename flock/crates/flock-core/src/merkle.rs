//! Merkle commitments.

#[cfg(feature = "hash-count")]
pub use flock_merkle::hash_count;
pub use flock_merkle::{
    BLAKE3_MAX_LEAF_BYTES, Blake3MerkleHash, Hash, HashKind, MerkleHash, SALTED_POSITION_BYTES, Sha256MerkleHash,
    blake3_absorb_leaf_slab_serial, blake3_finalize_salted_from_inner_serial,
    blake3_sme2_takes_leaves, cap_depth, cap_layer, hash_leaf, hash_leaves_serial, hash_pair,
    hash_parents_serial, hash_salted_leaf, hash_salted_leaves, hash_salted_leaves_serial,
    merkle_proof, merkle_proof_capped, merkle_root, merkle_root_with, merkle_tree,
    merkle_tree_from_prehashed_level, merkle_tree_salted, merkle_tree_sequential,
    merkle_tree_sequential_with, merkle_tree_with, verify_merkle_proof, verify_merkle_proof_capped,
    verify_merkle_proof_capped_with, verify_merkle_proof_with,
};
