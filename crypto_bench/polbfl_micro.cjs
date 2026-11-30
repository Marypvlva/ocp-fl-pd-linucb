// A real snarkjs invocation; never replaces a proof by a digest or a cost model.
const fs = require('node:fs');
const path = require('node:path');
const { performance } = require('node:perf_hooks');

async function main() {
  const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const packageDir = path.join(spec.author_root, 'node_modules', 'snarkjs');
  const packageInfo = JSON.parse(fs.readFileSync(path.join(packageDir, 'package.json'), 'utf8'));
  if (packageInfo.version !== '0.7.5') throw Error('Requires pinned snarkjs 0.7.5');
  const snarkjs = require(packageDir);
  const input = JSON.parse(fs.readFileSync(spec.input, 'utf8'));
  let start = performance.now();
  await snarkjs.wtns.calculate(input, spec.wasm, spec.witness, { sanityCheck: true });
  const witness_s = (performance.now() - start) / 1000;
  start = performance.now();
  const { proof, publicSignals } = await snarkjs.groth16.prove(spec.zkey, spec.witness, undefined, { singleThread: true });
  const proof_generation_s = (performance.now() - start) / 1000;
  const vk = JSON.parse(fs.readFileSync(spec.vkey, 'utf8'));
  start = performance.now();
  const verified = await snarkjs.groth16.verify(vk, publicSignals, proof);
  const proof_verification_s = (performance.now() - start) / 1000;
  const altered = [...publicSignals];
  altered[0] = (BigInt(altered[0]) + 1n).toString();
  start = performance.now();
  const alteredAccepted = await snarkjs.groth16.verify(vk, altered, proof);
  const tamper_verification_s = (performance.now() - start) / 1000;
  fs.writeFileSync(spec.proof, JSON.stringify(proof) + '\n');
  fs.writeFileSync(spec.public, JSON.stringify(publicSignals) + '\n');
  fs.writeFileSync(spec.result, JSON.stringify({
    classification: 'author-circuit sampled-SGD Groth16 microbenchmark',
    full_protocol: false, full_model_dimension_proved: false,
    sampled_coordinates: input.sampleIndices.length,
    witness_s, proof_generation_s, proof_verification_s, tamper_verification_s,
    verified, altered_public_signal_accepted: alteredAccepted,
    proof_json_bytes: fs.statSync(spec.proof).size,
    public_signals_json_bytes: fs.statSync(spec.public).size,
    peak_process_rss_bytes: process.resourceUsage().maxRSS * 1024,
    native_prover_single_thread: true,
  }, null, 2) + '\n');
  process.exit(verified && !alteredAccepted ? 0 : 2);
}

main().catch(error => { process.stderr.write(String(error.stack || error) + '\n'); process.exit(2); });
