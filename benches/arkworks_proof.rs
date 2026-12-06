//! Benchmark commit, prove, verify, and end-to-end execution with prepared caches.
//!
//! Run both curves with:
//! cargo bench --bench arkworks_proof --features bn254,bls12-381,prepared-cache

#![allow(missing_docs)]

use criterion::{criterion_group, criterion_main, Criterion};

macro_rules! bench_curve {
    ($module:ident, $backend:path, $curve:ident) => {
        mod $module {
            use backend::{
                init_cache, $curve as Curve, ArkFr, ArkworksPolynomial, Blake2bTranscript,
                G1Routines, G2Routines,
            };
            use criterion::{black_box, BenchmarkId, Criterion};
            use dory_pcs::mode::Transparent;
            use dory_pcs::primitives::arithmetic::Field;
            use dory_pcs::{prove, verify, Polynomial, ProverSetup};
            use $backend as backend;

            pub(super) fn bench(c: &mut Criterion) {
                let mut group = c.benchmark_group(stringify!($module));
                for log_n in [8, 12, 16] {
                    let nu = log_n / 2;
                    let sigma = nu;
                    let size = 1 << log_n;

                    let prover = ProverSetup::<Curve>::new(log_n);
                    let verifier = prover.to_verifier_setup();
                    init_cache(&prover.g1_vec, &prover.g2_vec);

                    let poly =
                        ArkworksPolynomial::new((0..size).map(|_| ArkFr::random()).collect());
                    let point: Vec<_> = (0..log_n).map(|_| ArkFr::random()).collect();
                    let evaluation = poly.evaluate(&point);
                    let (commitment, rows, blind) = poly
                        .commit::<Curve, Transparent, G1Routines>(nu, sigma, &prover)
                        .unwrap();
                    let (proof, _) = prove::<_, Curve, G1Routines, G2Routines, _, _, Transparent>(
                        &poly,
                        &point,
                        rows.clone(),
                        blind,
                        nu,
                        sigma,
                        &prover,
                        &mut Blake2bTranscript::new(b"dory-bench"),
                    )
                    .unwrap();

                    group.bench_function(BenchmarkId::new("commit", size), |b| {
                        b.iter(|| {
                            black_box(&poly)
                                .commit::<Curve, Transparent, G1Routines>(nu, sigma, &prover)
                                .unwrap()
                        });
                    });

                    group.bench_function(BenchmarkId::new("prove", size), |b| {
                        b.iter(|| {
                            prove::<_, Curve, G1Routines, G2Routines, _, _, Transparent>(
                                black_box(&poly),
                                black_box(&point),
                                black_box(rows.clone()),
                                black_box(blind),
                                nu,
                                sigma,
                                black_box(&prover),
                                &mut Blake2bTranscript::new(b"dory-bench"),
                            )
                            .unwrap()
                        });
                    });

                    group.bench_function(BenchmarkId::new("verify", size), |b| {
                        b.iter(|| {
                            verify::<_, Curve, G1Routines, G2Routines, _>(
                                black_box(commitment),
                                black_box(evaluation),
                                black_box(&point),
                                black_box(&proof),
                                black_box(verifier.clone()),
                                &mut Blake2bTranscript::new(b"dory-bench"),
                            )
                            .unwrap();
                        });
                    });

                    group.bench_function(BenchmarkId::new("end_to_end", size), |b| {
                        b.iter(|| {
                            let poly = ArkworksPolynomial::new(
                                (0..size).map(|_| ArkFr::random()).collect(),
                            );
                            let (commitment, rows, blind) = poly
                                .commit::<Curve, Transparent, G1Routines>(nu, sigma, &prover)
                                .unwrap();
                            let point: Vec<_> = (0..log_n).map(|_| ArkFr::random()).collect();
                            let evaluation = poly.evaluate(&point);
                            let (proof, _) =
                                prove::<_, Curve, G1Routines, G2Routines, _, _, Transparent>(
                                    &poly,
                                    &point,
                                    rows,
                                    blind,
                                    nu,
                                    sigma,
                                    &prover,
                                    &mut Blake2bTranscript::new(b"dory-bench"),
                                )
                                .unwrap();
                            verify::<_, Curve, G1Routines, G2Routines, _>(
                                commitment,
                                evaluation,
                                &point,
                                &proof,
                                verifier.clone(),
                                &mut Blake2bTranscript::new(b"dory-bench"),
                            )
                            .unwrap();
                        });
                    });
                }
                group.finish();
            }
        }
    };
}

#[cfg(feature = "bn254")]
bench_curve!(bn254, dory_pcs::backends::arkworks, BN254);
#[cfg(feature = "bls12-381")]
bench_curve!(
    bls12_381,
    dory_pcs::backends::arkworks::bls12_381,
    BLS12_381
);

fn bench_curves(c: &mut Criterion) {
    #[cfg(feature = "bn254")]
    bn254::bench(c);
    #[cfg(feature = "bls12-381")]
    bls12_381::bench(c);
}

criterion_group!(benches, bench_curves);
criterion_main!(benches);
