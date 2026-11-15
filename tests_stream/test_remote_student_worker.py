import threading,time,unittest
from unittest.mock import patch
from stream_train.remote_student_worker import consume

class WorkerTests(unittest.TestCase):
 def test_stop_waits_for_claimed_work_and_claims_no_more(self):
  stop=threading.Event();entered=threading.Event();release=threading.Event();calls=[]
  def one(*args):
   calls.append(1);entered.set();release.wait(2);return True
  result=[]
  with patch('stream_train.remote_student_worker.app.run_one',side_effect=one):
   t=threading.Thread(target=lambda:result.append(consume(None,None,1,stop)));t.start()
   self.assertTrue(entered.wait(1));stop.set();time.sleep(.05);self.assertTrue(t.is_alive())
   release.set();t.join(2)
  self.assertEqual(result,[0]);self.assertEqual(len(calls),1)
 def test_worker_error_stops_all(self):
  with patch('stream_train.remote_student_worker.app.run_one',side_effect=ValueError('private contents')):
   self.assertEqual(consume(None,None,2,threading.Event()),1)

if __name__=='__main__':unittest.main()
