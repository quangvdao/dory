//! Proof serialization round-trip tests

use super::*;
use crate::backend::{ArkDoryProof, ArkG2, ArkGT};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, SerializationError, Valid};
use dory_pcs::primitives::poly::Polynomial;
use dory_pcs::{prove, verify, Transparent};

fn make_transparent_proof() -> (ArkDoryProof, crate::backend::ArkGT, Vec<ArkFr>) {
    let (setup, verifier_setup) = test_setup_pair(4);

    let poly = random_polynomial(16);
    let point = random_point(4);
    let (tier_2, tier_1, commit_blind) = poly
        .commit::<Curve, Transparent, TestG1Routines>(2, 2, &setup)
        .unwrap();
    let mut transcript = fresh_transcript();
    let (proof, _) = prove::<_, Curve, TestG1Routines, TestG2Routines, _, _, Transparent>(
        &poly,
        &point,
        tier_1,
        commit_blind,
        2,
        2,
        &setup,
        &mut transcript,
    )
    .unwrap();

    // Sanity: verify before serialization
    let eval = poly.evaluate(&point);
    let mut vt = fresh_transcript();
    verify::<_, Curve, TestG1Routines, TestG2Routines, _>(
        tier_2,
        eval,
        &point,
        &proof,
        verifier_setup,
        &mut vt,
    )
    .unwrap();

    (proof, tier_2, point)
}

#[test]
fn test_transparent_proof_roundtrip_compressed() {
    let (proof, _, _) = make_transparent_proof();

    let mut buf = Vec::new();
    proof.serialize_compressed(&mut buf).unwrap();
    assert_eq!(buf.len(), proof.compressed_size());

    let decoded = ArkDoryProof::deserialize_compressed(&buf[..]).unwrap();
    assert_eq!(proof, decoded);
}

#[test]
fn test_transparent_proof_roundtrip_uncompressed() {
    let (proof, _, _) = make_transparent_proof();

    let mut buf = Vec::new();
    proof.serialize_uncompressed(&mut buf).unwrap();
    assert_eq!(buf.len(), proof.uncompressed_size());

    let decoded = ArkDoryProof::deserialize_uncompressed(&buf[..]).unwrap();
    assert_eq!(proof, decoded);
}

fn out_of_subgroup_g2() -> ArkG2 {
    use crate::engine::{Fq2, G2Affine};

    let point = (0..64u64)
        .filter_map(|x| G2Affine::get_point_from_x_unchecked(Fq2::from(x), false))
        .find(|point| !point.is_in_correct_subgroup_assuming_on_curve())
        .expect("test fixture needs a G2 point outside the subgroup");
    ArkG2(point.into())
}

fn assert_collection_rejects(valid: &ArkDoryProof, invalid: ArkDoryProof) {
    assert!(matches!(
        invalid.check(),
        Err(SerializationError::InvalidData)
    ));
    let mut bytes = Vec::new();
    vec![valid.clone(), invalid]
        .serialize_compressed(&mut bytes)
        .unwrap();
    assert!(matches!(
        Vec::<ArkDoryProof>::deserialize_compressed(&bytes[..]),
        Err(SerializationError::InvalidData)
    ));
}

fn assert_collection_roundtrip(proof: &ArkDoryProof) {
    let proofs = vec![proof.clone(), proof.clone()];
    let mut bytes = Vec::new();
    proofs.serialize_compressed(&mut bytes).unwrap();
    assert_eq!(
        Vec::<ArkDoryProof>::deserialize_compressed(&bytes[..]).unwrap(),
        proofs
    );
}

#[test]
fn checked_proof_collection_validates_transparent_messages() {
    let (proof, _, _) = make_transparent_proof();
    assert_collection_roundtrip(&proof);

    let invalid_gt = ArkGT(ark_ec::pairing::PairingOutput(
        crate::engine::Fq12::default(),
    ));
    let invalid_g2 = out_of_subgroup_g2();

    let mut invalid = proof.clone();
    invalid.vmv_message.c = invalid_gt;
    assert_collection_rejects(&proof, invalid);

    let mut invalid = proof.clone();
    invalid.first_messages[0].e2_beta = invalid_g2;
    assert_collection_rejects(&proof, invalid);

    let mut invalid = proof.clone();
    invalid.second_messages[0].e2_plus = invalid_g2;
    assert_collection_rejects(&proof, invalid);

    let mut invalid = proof.clone();
    invalid.final_message.as_mut().unwrap().e2 = invalid_g2;
    assert_collection_rejects(&proof, invalid);
}

#[test]
fn oversized_round_count_is_rejected_before_reading_messages() {
    let (proof, _, _) = make_transparent_proof();
    let mut bytes = Vec::new();
    proof
        .vmv_message
        .c
        .serialize_compressed(&mut bytes)
        .unwrap();
    proof
        .vmv_message
        .d2
        .serialize_compressed(&mut bytes)
        .unwrap();
    proof
        .vmv_message
        .e1
        .serialize_compressed(&mut bytes)
        .unwrap();
    u64::BITS.serialize_compressed(&mut bytes).unwrap();

    assert!(matches!(
        ArkDoryProof::deserialize_compressed(&bytes[..]),
        Err(SerializationError::InvalidData)
    ));
}

#[test]
fn test_transparent_proof_roundtrip_verifies() {
    let (setup, verifier_setup) = test_setup_pair(4);

    let poly = random_polynomial(16);
    let point = random_point(4);
    let (tier_2, tier_1, commit_blind) = poly
        .commit::<Curve, Transparent, TestG1Routines>(2, 2, &setup)
        .unwrap();

    let mut transcript = fresh_transcript();
    let (proof, _) = prove::<_, Curve, TestG1Routines, TestG2Routines, _, _, Transparent>(
        &poly,
        &point,
        tier_1,
        commit_blind,
        2,
        2,
        &setup,
        &mut transcript,
    )
    .unwrap();

    // Round-trip through serialization
    let mut buf = Vec::new();
    proof.serialize_compressed(&mut buf).unwrap();
    let decoded = ArkDoryProof::deserialize_compressed(&buf[..]).unwrap();

    // Verify the deserialized proof
    let eval = poly.evaluate(&point);
    let mut vt = fresh_transcript();
    verify::<_, Curve, TestG1Routines, TestG2Routines, _>(
        tier_2,
        eval,
        &point,
        &decoded,
        verifier_setup,
        &mut vt,
    )
    .unwrap();
}

#[cfg(feature = "zk")]
mod zk_roundtrip {
    use super::*;
    use dory_pcs::{prove, verify, ZK};

    fn make_zk_proof() -> (ArkDoryProof, crate::backend::ArkGT, Vec<ArkFr>) {
        let (setup, verifier_setup) = test_setup_pair(4);

        let poly = random_polynomial(16);
        let point = random_point(4);
        let (tier_2, tier_1, commit_blind) = poly
            .commit::<Curve, Transparent, TestG1Routines>(2, 2, &setup)
            .unwrap();

        let mut transcript = fresh_transcript();
        let (proof, _) = prove::<_, Curve, TestG1Routines, TestG2Routines, _, _, ZK>(
            &poly,
            &point,
            tier_1,
            commit_blind,
            2,
            2,
            &setup,
            &mut transcript,
        )
        .unwrap();

        // Sanity: ZK fields must be populated
        assert!(proof.e2.is_some());
        assert!(proof.y_com.is_some());
        assert!(proof.sigma1_proof.is_some());
        assert!(proof.sigma2_proof.is_some());
        assert!(proof.scalar_product_proof.is_some());

        let eval = poly.evaluate(&point);
        let mut vt = fresh_transcript();
        verify::<_, Curve, TestG1Routines, TestG2Routines, _>(
            tier_2,
            eval,
            &point,
            &proof,
            verifier_setup,
            &mut vt,
        )
        .unwrap();

        (proof, tier_2, point)
    }

    #[test]
    fn test_zk_proof_roundtrip_compressed() {
        let (proof, _, _) = make_zk_proof();

        let mut buf = Vec::new();
        proof.serialize_compressed(&mut buf).unwrap();
        assert_eq!(buf.len(), proof.compressed_size());

        let decoded = ArkDoryProof::deserialize_compressed(&buf[..]).unwrap();
        assert_eq!(proof, decoded);
    }

    #[test]
    fn checked_proof_collection_validates_zk_messages() {
        let (proof, _, _) = make_zk_proof();
        assert_collection_roundtrip(&proof);

        let invalid_gt = ArkGT(ark_ec::pairing::PairingOutput(
            crate::engine::Fq12::default(),
        ));
        let invalid_g2 = out_of_subgroup_g2();

        let mut invalid = proof.clone();
        invalid.e2 = Some(invalid_g2);
        assert_collection_rejects(&proof, invalid);

        let mut invalid = proof.clone();
        invalid.sigma1_proof.as_mut().unwrap().a1 = invalid_g2;
        assert_collection_rejects(&proof, invalid);

        let mut invalid = proof.clone();
        invalid.sigma2_proof.as_mut().unwrap().a = invalid_gt;
        assert_collection_rejects(&proof, invalid);

        let mut invalid = proof.clone();
        invalid.scalar_product_proof.as_mut().unwrap().p1 = invalid_gt;
        assert_collection_rejects(&proof, invalid);
    }

    #[test]
    fn test_zk_proof_roundtrip_verifies() {
        let (setup, verifier_setup) = test_setup_pair(4);

        let poly = random_polynomial(16);
        let point = random_point(4);
        let (tier_2, tier_1, commit_blind) = poly
            .commit::<Curve, Transparent, TestG1Routines>(2, 2, &setup)
            .unwrap();

        let mut transcript = fresh_transcript();
        let (proof, _) = prove::<_, Curve, TestG1Routines, TestG2Routines, _, _, ZK>(
            &poly,
            &point,
            tier_1,
            commit_blind,
            2,
            2,
            &setup,
            &mut transcript,
        )
        .unwrap();

        let mut buf = Vec::new();
        proof.serialize_compressed(&mut buf).unwrap();
        let decoded = ArkDoryProof::deserialize_compressed(&buf[..]).unwrap();

        let eval = poly.evaluate(&point);
        let mut vt = fresh_transcript();
        verify::<_, Curve, TestG1Routines, TestG2Routines, _>(
            tier_2,
            eval,
            &point,
            &decoded,
            verifier_setup,
            &mut vt,
        )
        .unwrap();
    }

    #[test]
    fn test_zk_proof_larger_size_than_transparent() {
        let (zk_proof, _, _) = make_zk_proof();
        let (transparent_proof, _, _) = super::make_transparent_proof();

        let zk_size = zk_proof.compressed_size();
        let transparent_size = transparent_proof.compressed_size();

        assert!(
            zk_size > transparent_size,
            "ZK proof ({zk_size}) should be larger than transparent ({transparent_size})"
        );
    }
}
