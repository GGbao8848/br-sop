"""RTSP regression tests. Loopback only, no real credentials or cameras."""
import queue
import socketserver
import threading
import unittest
from unittest.mock import Mock, patch

import field_station as station


class RejectLogin(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(4)
        while line := self.rfile.readline():
            method=line.split()[0]
            headers={}
            while (line:=self.rfile.readline().strip()):
                name,value=line.split(b":",1)
                headers[name.lower()]=value.strip()
            if method==b"DESCRIBE":
                if b"authorization" in headers:
                    self.server.attempts+=1
                response=b'401 Unauthorized\r\nWWW-Authenticate: Basic realm="test"'
            else:
                response=b'200 OK\r\nPublic: OPTIONS, DESCRIBE'
            self.wfile.write(b"RTSP/1.0 "+response+b"\r\nCSeq: "+headers[b"cseq"]+b"\r\n\r\n")
            if b"authorization" in headers:return


class CameraTests(unittest.TestCase):
    def camera(self,url):
        cam=station.Camera("top",url,threading.Event(),queue.Queue(),None)
        cam.live=Mock()
        return cam

    def test_real_ffmpeg_401_stops_shared_session(self):
        with socketserver.ThreadingTCPServer(("127.0.0.1",0),RejectLogin) as server:
            server.attempts=0
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            cam=self.camera(f"rtsp://dummy:testonly@127.0.0.1:{server.server_address[1]}/test")
            try:
                cam.worker.start()
                cam.worker.join(7)
                self.assertFalse(cam.worker.is_alive())
                self.assertTrue(cam.stop.is_set())
                self.assertEqual(server.attempts,1)
                kind,msg=cam.ui.get_nowait()
                self.assertEqual(kind,"rejected")
                self.assertIn("401",msg)
                self.assertNotIn("testonly",msg)
            finally:
                cam.stop.set()
                server.shutdown()
                thread.join()

    def test_network_down_then_recover_then_reject(self):
        cam=self.camera("unused")
        with patch.object(station,"port_ready",side_effect=[False,False,True]), \
             patch.object(cam.stop,"wait",return_value=False), \
             patch.object(station.cv,"VideoCapture") as open_stream:
            open_stream.return_value.isOpened.return_value=False
            cam.capture("unused")
            self.assertTrue(cam.stop.is_set())
            open_stream.assert_called_once()
            open_stream.return_value.release.assert_called_once()

    def test_established_stream_reconnects_once_on_drop(self):
        cam=self.camera("unused")
        with patch.object(station,"port_ready",return_value=True), \
             patch.object(cam.stop,"wait",return_value=False), \
             patch.object(cam,"read_stream",side_effect=[None,station.StreamRejected("failed")]) as read:
            cam.capture("unused")
            self.assertEqual(read.call_count,2)
            cam.live.fault.assert_called_once()
            self.assertTrue(cam.stop.is_set())
