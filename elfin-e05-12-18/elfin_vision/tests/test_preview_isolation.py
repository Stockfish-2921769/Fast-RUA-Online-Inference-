"""预演不得创建或覆盖常驻执行端监听的目标文件。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import grasp_target as gt
import publish_target as pt
from test_route_a import _grasp_fixture


class PreviewIsolationTests(unittest.TestCase):
    def preview(self, existing=False, failure=False):
        payload,cfg=_grasp_fixture()
        writes=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'config.json';pending=root/'controller_pending.json'
            config.write_text(json.dumps(cfg),encoding='utf8')
            marker=b'EXISTING ROBOT TARGET'
            if existing:pending.write_bytes(marker)
            def publisher(args):
                path=Path(args[args.index('--pending')+1]);writes.append(path)
                path.write_text(json.dumps(payload),encoding='utf8')
                return 2 if failure else 0
            with patch.object(pt,'main',side_effect=publisher),patch.object(gt,'load_elfin',side_effect=AssertionError('预演不得加载机器人接口')),contextlib.redirect_stdout(io.StringIO()):
                rc=gt.main(['--config',str(config),'--pending',str(pending),
                            '--result-json','fake-result.json','--dry-run'])
            self.assertEqual(rc,2 if failure else 0)
            self.assertEqual(len(writes),1)
            self.assertNotEqual(writes[0],pending)
            self.assertFalse(writes[0].exists())
            if existing:self.assertEqual(pending.read_bytes(),marker)
            else:self.assertFalse(pending.exists())

    def test_no_real_target_created(self):self.preview()
    def test_existing_real_target_not_overwritten(self):self.preview(existing=True)
    def test_failed_preview_is_also_isolated(self):self.preview(failure=True)


if __name__=='__main__':unittest.main()
