from types import SimpleNamespace
import unittest
import uuid

from adaptive_planning.ba_transport import CachedWorker,compute_digest
from adaptive_planning.tcp_runtime import WorkerService,make_model,flatten_model
from adaptive_planning.training import make_workers


class RecoverySecurityTests(unittest.TestCase):
    def setUp(self):
        self.session=uuid.uuid4().hex
        self.server=SimpleNamespace(session=self.session)
        groups,_,_=make_workers(4)
        self.worker=CachedWorker(WorkerService('w0',groups[0],sum(len(y) for _,y in groups),8))
        self.payload=flatten_model(make_model(5,8,.5))

    def compute(self,method='P'):
        body=dict(method=method,missing_projection=False,missing_compute=False,selected_examples=574)
        header=dict(kind='compute',sender='coordinator',round=1,session=self.session,body=body)
        answer=self.worker.handle(header,self.payload,self.server)
        return body,answer

    def resume(self,body,**changes):
        h=dict(kind='resume_compute',sender='coordinator',round=1,session=self.session,
               body={'request_sha256':compute_digest(body,self.payload)})
        h.update(changes)
        return self.worker.handle(h,b'',self.server)

    def test_cached_projection_receipt_does_not_disclose_full_update(self):
        body,result=self.compute('P');self.assertEqual(result[1],b'')
        self.assertEqual(self.resume(body),result)
        self.assertEqual(self.worker.service.round_id,1)

    def test_cached_signed_packet_is_identical_not_recomputed(self):
        body,result=self.compute('B');old=self.worker.service.worker.update.copy()
        self.assertEqual(self.resume(body),result)
        self.assertTrue((old==self.worker.service.worker.update).all())

    def test_changed_method_or_model_cannot_open_projection_as_full(self):
        body,_=self.compute('P');body=dict(body,method='B')
        with self.assertRaises(ValueError):self.resume(body)

    def test_wrong_session_or_stale_round_is_rejected(self):
        body,_=self.compute('P')
        with self.assertRaises(ValueError):self.resume(body,session=uuid.uuid4().hex)
        with self.assertRaises(ValueError):self.resume(body,round=0)

    def test_missing_compute_receipt_requests_fresh_delivery(self):
        body=dict(method='P',missing_projection=False,missing_compute=False,selected_examples=574)
        self.assertEqual(self.resume(body),({'resume_ready':False},b''))

    def test_repeated_original_compute_still_rejected(self):
        self.compute('P')
        with self.assertRaises(ValueError):self.compute('P')


if __name__=='__main__':unittest.main()
