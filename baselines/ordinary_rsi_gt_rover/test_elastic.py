import unittest
from elastic import decisions, remaining_capacity


class ElasticTest(unittest.TestCase):
    def test_partial_vc_allocation_reserves_outstanding_cards_and_cores(self):
        jobs={'independent':{'GPU':'1','CPU':'12'},'ours':{'GPU':'25','CPU':'200'}}
        recs=[('ours',{'cards':27,'cpus':216}),('queued',{'cards':4,'cpus':28})]
        self.assertEqual(remaining_capacity(jobs,recs),(0,0))
        del jobs['independent']
        self.assertEqual(remaining_capacity(jobs,recs),(1,12))

    def test_pending_work_does_not_double_reserve_starting_pods(self):
        cards = {'n0_g0': {'active_jobs': []}, 'aux_used_gpu': {'active_jobs':['running']}}
        groups = [('used',1,False),('starting',5,False),('retired',5,True)]
        self.assertEqual(decisions(groups,cards,8,0,7),([],2))
        self.assertEqual(decisions(groups,cards,80,0,3),([],3))

    def test_drain_only_confirmed_surplus_after_quiet_window(self):
        cards = {'aux_partial_a':{'active_jobs':[]},'aux_partial_b':{'active_jobs':['running']},
                 'aux_full_a':{'active_jobs':['running']}}
        groups = [('partial',2,False),('full',1,False),('starting',2,False)]
        self.assertEqual(decisions(groups,cards,0,149,32),([],0))
        self.assertEqual(decisions(groups,cards,0,150,32),(['partial'],0))
        self.assertEqual(decisions(groups,cards,2,150,32),([],0))
