"""Small deterministic technical fixtures; measured crypto is never mocked."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import unittest

import numpy as np
from cryptography.exceptions import InvalidSignature, InvalidTag

from crypto_bench import primitives as c
from crypto_bench.client import Client
from crypto_bench.artifact_checks import known_relation_hash_fixture
from crypto_bench.fixtures import create, load
from crypto_bench.plans import create as create_plan, verify, audit, export, network_config
from crypto_bench.runner import PROTOCOLS, SCENARIOS, run_case
from crypto_bench.transport import Endpoint
from crypto_bench.wire import Wire, PREFIX


class PrimitiveTests(unittest.TestCase):
    def test_unknown_relation_bases_and_point_encoding(self):
        points=c.bases(8)
        self.assertEqual(len(set(c.point_encode(p) for p in points)),8)
        for p in [0*c.G,*points]:
            self.assertEqual(c.point_decode(c.point_encode(p)),p)
        for bad in ('01','02','ff'*33):
            with self.assertRaises(ValueError):c.point_decode(bad)

    def test_hash_homomorphism_and_changed_aggregate(self):
        points=c.bases(3);x=[1,-2,3];y=[4,5,-6]
        self.assertEqual(c.vector_hash(c.vector_sum([x,y],3),points),c.vector_hash(x,points)+c.vector_hash(y,points))
        self.assertNotEqual(c.vector_hash(x,points),c.vector_hash([2,-2,3],points))

    def test_known_upstream_relations_fixture_is_not_a_secure_baseline(self):
        example=known_relation_hash_fixture()
        self.assertTrue(example['equal_hash'])
        self.assertNotEqual(example['original'],example['changed'])

    def test_shamir_reconstructs_exact_32_byte_seeds(self):
        values=[os.urandom(32),b'\xff'*32]
        shares=c.share_bytes(values,3)
        for ids in ((0,1,2),(0,2,3)):
            self.assertEqual(c.combine_bytes([(i,shares[i]) for i in ids],3,[32,32]),values)
        with self.assertRaises(ValueError):c.combine_bytes([(0,shares[0]),(1,shares[1])],3,[32,32])
        with self.assertRaises(ValueError):c.combine_bytes([(0,shares[0])]*3,3,[32,32])

    def test_real_aead_and_context_binding(self):
        key=os.urandom(32);box=c.seal(key,dict(secret='share'),b'round1')
        self.assertEqual(c.unseal(key,box,b'round1'),{'secret':'share'})
        with self.assertRaises(InvalidTag):c.unseal(key,box,b'round2')
        damaged=box[:-2]+('00' if box[-2:]!='00' else '01')
        with self.assertRaises(InvalidTag):c.unseal(key,damaged,b'round1')

    def test_field_vectors_are_canonical_and_nonwrapping_fixture(self):
        self.assertEqual(c.signed_values(c.vector_unpack(c.vector_pack([-1,2]),2)),[-1,2])
        with self.assertRaises(ValueError):c.vector_unpack(c.Q.to_bytes(32,'big'),1)
        with self.assertRaises(ValueError):c.vector_unpack(b'\0',1)

    def test_commitment_changes_with_message_randomness_context(self):
        original=c.commit(b'a','seed',b'secret',b'random')
        for context,message,blind in [(b'b',b'secret',b'random'),(b'a',b'other',b'random'),(b'a',b'secret',b'other')]:
            self.assertNotEqual(original,c.commit(context,'seed',message,blind))


class StateTests(unittest.TestCase):
    def setup_clients(self):
        clients=[Client() for _ in range(4)];identities={}
        for i,client in enumerate(clients):
            args=dict(id=i,dimension=2,threshold=3,protocol='verifl2022',session='fixed-test-session',fixture_sha256='00'*32)
            result,_=client.initialize(args,np.array([i,1],dtype='<i8').tobytes())
            identities[str(i)]=result['signing_key']
        ads=[client.advertise(dict(identities=identities),b'')[0] for client in clients]
        return clients,ads

    def test_cannot_open_seeds_before_publishing_aggregate(self):
        clients,ads=self.setup_clients()
        clients[0].share(dict(adverts=ads),b'')
        with self.assertRaises(ValueError):clients[0].opening(dict(syncs=[]),b'')
        self.assertEqual(clients[0].stage,'shared')

    def test_signed_key_substitution_is_rejected(self):
        clients,ads=self.setup_clients()
        ads[1]['body']['mask']=ads[2]['body']['mask']
        with self.assertRaises(InvalidSignature):clients[0].share(dict(adverts=ads),b'')

    def test_threshold_two_is_not_silently_enabled(self):
        with self.assertRaises(ValueError):
            Client().initialize(dict(id=0,dimension=1,threshold=2),b'\0'*8)

    def test_remote_launch_blocked_before_ssh(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                Endpoint(0,temp,network_config(),placement={'remote_dir':'/opt/research/ocp-crypto-benchmark'},queue_drained=False)

    def test_frozen_author_files_unchanged(self):
        root=Path(__file__).resolve().parents[2]
        changed=subprocess.check_output(['git','diff','--name-only','v0.10.0-rc.1','--','adaptive_planning','contracts','pyproject.toml','deploy/finite_service','configs/finite_service'],cwd=root,text=True)
        self.assertEqual(changed,'')

    def test_optional_zk_adapter_fails_closed_without_pinned_artifacts(self):
        from crypto_bench.polbfl_micro import run
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises((ValueError,subprocess.CalledProcessError)):
                run(Path(__file__).resolve().parents[2],root/'missing.json',root/'input.json',root/'output')
            self.assertFalse((root/'output/result.json').exists())


class TransportTests(unittest.TestCase):
    def test_actual_frame_bytes_and_lossless_codec(self):
        left,right=socket.socketpair()
        try:
            a=Wire(left.fileno(),left.fileno());b=Wire(right.fileno(),right.fileno())
            payload=b'abc'*1000
            sender=threading.Thread(target=lambda:a.send(dict(stage='real-frame'),payload));sender.start()
            meta,data=b.receive();sender.join()
            self.assertEqual(data,payload);self.assertEqual(meta,dict(stage='real-frame'))
            self.assertEqual(a.tx,b.rx);self.assertLess(a.tx,len(payload))
        finally:left.close();right.close()

    def test_oversized_frame_rejected_before_payload_allocation(self):
        left,right=socket.socketpair()
        try:
            left.sendall(PREFIX.pack(2**31,0))
            with self.assertRaises(ValueError):Wire(right.fileno(),right.fileno()).receive()
        finally:left.close();right.close()


class PhysicalProtocolTests(unittest.TestCase):
    def test_both_protocols_with_real_tampering_and_disconnects(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture=root/'updates.npy';create(fixture,kind='synthetic',dimension=8)
            for method in PROTOCOLS:
                for scenario in SCENARIOS:
                    with self.subTest(method=method,scenario=scenario):
                        row=run_case(fixture,root/(method+'_'+scenario),protocol=method,scenario=scenario)
                        if scenario in ('honest','drop_before_upload','drop_after_upload'):
                            self.assertTrue(row['protocol_accepted'],row['error'])
                            self.assertTrue(row['evaluator_truth_match'])
                            self.assertEqual(row['ocp_full_roster_accepted'],scenario!='drop_before_upload')
                        elif scenario=='tamper_aggregate':
                            self.assertEqual(row['outcome'],'rejected_tampering',row['error'])
                        else:
                            self.assertEqual(row['outcome'],'protocol_abort')
                            self.assertIn('Fewer than t',row['error']['message'])
                        self.assertGreater(row['application_bytes'],0)
                        if scenario.startswith('drop') or scenario=='insufficient_quorum':
                            self.assertTrue(all(e['real_process_disconnected'] for e in row['drop_events']))

    def test_frozen_plan_audit_export_and_negative_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture=root/'updates.npy';create(fixture,kind='synthetic',dimension=4)
            plan=create_plan(root/'series',fixture,protocols=['lightverifl_layer'],scenarios=['tamper_aggregate'])
            from crypto_bench.plans import run
            self.assertTrue(run(root/'series')['complete']);self.assertTrue(audit(root/'series')['complete'])
            exported=export(root/'series',root/'export');self.assertEqual(exported['rows'],1)
            row=json.loads((root/'export/results.json').read_text())[0]
            self.assertFalse(row['protocol_accepted']);self.assertEqual(row['outcome'],'rejected_tampering')
            path=root/'series/plan.json';path.write_text(path.read_text()+' ')
            with self.assertRaises(ValueError):verify(root/'series')
            self.assertEqual(plan['dimension'],4)

    def test_same_fixture_hashes_for_both_methods(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture=root/'updates.npy';meta=create(fixture,kind='synthetic',dimension=3)
            rows=[run_case(fixture,root/m,protocol=m) for m in PROTOCOLS]
            self.assertEqual(rows[0]['input_rows_sha256'],rows[1]['input_rows_sha256'])
            self.assertEqual(rows[0]['expected_vector_sha256'],rows[1]['expected_vector_sha256'])
            self.assertEqual(rows[0]['fixture_sha256'],meta['sha256'])
            data=bytearray(fixture.read_bytes());data[-1]^=1;fixture.write_bytes(data)
            with self.assertRaises(ValueError):load(fixture)


if __name__=='__main__':unittest.main()
