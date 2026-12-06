import hashlib, json, math, struct, unittest, zipfile, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
F = ROOT/'fixtures'/'synthetic'
def read(path): return json.loads(path.read_text(encoding='utf-8'))
class StarterTests(unittest.TestCase):
    def setUp(self):
        raw=(F/'synthetic.glb').read_bytes(); magic,version,total=struct.unpack_from('<4sII',raw)
        self.assertEqual((magic,version,total),(b'glTF',2,len(raw)))
        size,kind=struct.unpack_from('<I4s',raw,12); self.assertEqual(kind,b'JSON'); self.g=json.loads(raw[20:20+size]); length,kind=struct.unpack_from('<I4s',raw,20+size); self.assertEqual(kind,b'BIN\x00'); self.bin=raw[28+size:]; self.assertEqual(len(self.bin),length)
        self.m=read(F/'manifest.json'); self.r=read(F/'regions.json'); self.c=read(F/'changes.json'); self.tools=read(ROOT/'shared/tools.json')
    def accessor(self,i,fmt,width):
        a=self.g['accessors'][i]; v=self.g['bufferViews'][a['bufferView']]; return struct.unpack_from('<'+fmt*(a['count']*width),self.bin,v['byteOffset'])
    def test_texture_and_bounds(self):
        for v in self.g['bufferViews']: self.assertLessEqual(v['byteOffset']+v['byteLength'],len(self.bin))
        image=self.g['images'][0]; v=self.g['bufferViews'][image['bufferView']]; png=self.bin[v['byteOffset']:v['byteOffset']+v['byteLength']]; self.assertEqual(png[:8],b'\x89PNG\r\n\x1a\n'); self.assertEqual(struct.unpack_from('>II',png,16),(2,2))
        self.assertEqual(self.g['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index'],0)
        self.assertTrue(all(math.isfinite(v) for v in self.accessor(0,'f',3)))
    def test_topology_and_masks(self):
        n=self.r['vertex_count']; indices=self.accessor(3,'I',1); self.assertEqual(n,self.g['accessors'][0]['count']); self.assertTrue(all(0<=i<n for i in indices)); self.assertEqual(len(indices)%3,0)
        expected='sha256:'+hashlib.sha256(struct.pack('<I',n)+struct.pack('<'+'I'*len(indices),*indices)).hexdigest()
        self.assertEqual(self.m['topology_id'],expected); self.assertEqual(self.r['topology_id'],expected); self.assertEqual(self.c['topology_id'],expected)
        self.assertEqual(len(self.r['source_vertex_ids']),n); self.assertEqual(set(self.r['regions']),set(self.tools))
        for r in self.r['regions'].values():
            self.assertEqual(len(r['indices']),len(r['weights'])); self.assertTrue(all(0<=i<n for i in r['indices'])); self.assertTrue(all(0<=w<=1 for w in r['weights']))
            weights=dict(zip(r['indices'],r['weights'])); by_source={}
            for i,s in enumerate(self.r['source_vertex_ids']):
                self.assertEqual(by_source.setdefault(s,weights.get(i,0)),weights.get(i,0))
    def test_synthetic_and_changes(self):
        self.assertTrue(self.m['synthetic']); self.assertFalse(self.m['scale']['absolute_verified']); self.assertEqual(self.m['timings_ms'],{}); self.assertEqual(set(self.c['applied']),set(self.tools)); self.assertTrue(all(x==0 for x in self.c['applied'].values()))
        self.assertEqual(sum(tool["tier"] == "base" for tool in self.tools.values()), 6)
        self.assertEqual(sum(tool["tier"] == "extra" for tool in self.tools.values()), 6)
    def test_project_layout(self):
        required = (
            "backend/app/main.py", "backend/adapters/flame_multiview.py", "backend/adapters/dense_surface.py",
            "frontend/index.html", "frontend/src/app.js", "frontend/src/viewer.js",
            "shared/tools.json", "docs/licenses.md", "docs/AGE_Sunum_ve_Teknik_Ozet.md", "README.md",
        )
        for rel in required:
            self.assertTrue((ROOT / rel).is_file(), f"Missing required project file: {rel}")
if __name__=='__main__': unittest.main()
