"""CPU-only tests for independent downloads and safe, repeatable extraction."""
import contextlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import fetch


class Preparation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {}

    def record(self, p, group):
        self.files[str(p.relative_to(self.root))] = dict(group=group, size=p.stat().st_size, sha256=fetch.digest(p))

    def test_split_tar(self):
        dest = self.root / 'dataset'
        dest.mkdir()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:gz') as tar:
            meta = json.dumps(dict(total_frames=1,total_episodes=1)).encode()
            f = tarfile.TarInfo('robotwin2.0/meta/info.json')
            f.size = len(meta)
            tar.addfile(f, io.BytesIO(meta))
        blob = buf.getvalue()
        for i in range(8):
            p = dest / f'robotwin2.0.tar.gz.part-{i:02d}'
            p.write_bytes(blob[len(blob)*i//8:len(blob)*(i+1)//8])
            self.record(p, 'dataset')
        with patch.object(fetch, "FILES", self.files):
            fetch.prepare(self.root, ['dataset'])
            fetch.prepare(self.root, ['dataset'])
            fetch.prepare(self.root, ['dataset'], verify=True)
            p.write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                fetch.prepare(self.root, ['dataset'])

    def test_zip(self):
        (self.root / 'simulator').mkdir()
        for name in ['embodiments','objects','background_texture']:
            p = self.root / 'simulator' / (name + '.zip')
            with zipfile.ZipFile(p, 'w') as z:
                z.writestr(name+'/one','x')
            self.record(p, 'simulator')
        with patch.object(fetch, 'FILES', self.files):
            fetch.prepare(self.root, ['simulator'])
            fetch.prepare(self.root, ['simulator'], verify=True)

    def test_partial(self):
        p = self.root / 'test'
        tmp = self.root / 'test.partial'
        tmp.write_bytes(b'whole')
        fetch.fetch(p,dict(size=5,sha256=fetch.digest(tmp)))
        self.assertEqual(p.read_bytes(),b'whole')

    def test_catalog(self):
        self.assertEqual(len(fetch.FILES),24)
        for rel,r in fetch.FILES.items():
            self.assertFalse(Path(rel).is_absolute())
            self.assertNotIn("..", Path(rel).parts)
            self.assertTrue(r['url'].startswith(('https://huggingface.co/', 'https://www.modelscope.cn/')))
            self.assertRegex(r['sha256'], r'^[0-9a-f]{64}$')


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
