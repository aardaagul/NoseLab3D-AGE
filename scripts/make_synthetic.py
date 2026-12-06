"""Deterministic textured abstract octahedron; NOT a face or reconstruction."""
import hashlib, json, math, struct, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'fixtures' / 'synthetic'
TOOLS = json.loads((ROOT / 'shared/tools.json').read_text(encoding='utf-8'))

def png():
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name+data)&0xffffffff)
    colors = [(40,100,200),(245,180,40),(45,180,130),(245,245,245)]
    raw = b''.join(b'\x00'+bytes(v for c in row for v in c) for row in [colors[:2],colors[2:]])
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',2,2,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')

def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

def make():
    OUT.mkdir(parents=True,exist_ok=True)
    base=[(.045,0,0),(-.045,0,0),(0,.065,0),(0,-.065,0),(0,0,.055),(0,0,-.045)]
    faces=[(4,0,2),(4,2,1),(4,1,3),(4,3,0),(5,2,0),(5,1,2),(5,3,1),(5,0,3)]
    positions=[]; normals=[]; uv=[]; source=[]
    for face in faces:
        a,b,c=[base[i] for i in face]; u=[b[i]-a[i] for i in range(3)]; v=[c[i]-a[i] for i in range(3)]
        n=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]); length=math.sqrt(sum(x*x for x in n))
        for i,tex in zip(face,[(0,0),(1,0),(.5,1)]):
            positions.append(base[i]); normals.append(tuple(x/length for x in n)); uv.append(tex); source.append(i)
    indices=list(range(len(positions))); n=len(indices)
    topology='sha256:'+hashlib.sha256(struct.pack('<I',n)+struct.pack('<'+'I'*n,*indices)).hexdigest()
    buf=bytearray(); views=[]; access=[]
    def add(data,target=None):
        while len(buf)%4: buf.append(0)
        view={'buffer':0,'byteOffset':len(buf),'byteLength':len(data)}
        if target: view['target']=target
        views.append(view); buf.extend(data); return len(views)-1
    def vector(values,kind):
        flat=[x for row in values for x in row]
        a={'bufferView':add(struct.pack('<'+'f'*len(flat),*flat),34962),'componentType':5126,'count':len(values),'type':kind}
        if not access:
            a.update(min=[min(row[i] for row in values) for i in range(3)],max=[max(row[i] for row in values) for i in range(3)])
        access.append(a)
    vector(positions,'VEC3'); vector(normals,'VEC3'); vector(uv,'VEC2')
    access.append({'bufferView':add(struct.pack('<'+'I'*n,*indices),34963),'componentType':5125,'count':n,'type':'SCALAR'})
    image_view=add(png()); gltf={'asset':{'version':'2.0','generator':'NoseLab synthetic fixture','extras':{'synthetic':True}},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':'SYNTHETIC ABSTRACT SHAPE'}],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0}]}],'materials':[{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':.8}}],'textures':[{'source':0}],'images':[{'bufferView':image_view,'mimeType':'image/png'}],'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':access}
    j=json.dumps(gltf,separators=(',',':')).encode(); j+=b' '*((-len(j))%4); buf.extend(b'\x00'*((-len(buf))%4))
    out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\x00')+buf
    (OUT/'synthetic.glb').write_bytes(out)
    mask={}
    for tool in TOOLS:
        selected=[i for i,s in enumerate(source) if s in ({4,0,1} if 'width' in tool else {4})]
        mask[tool]={'indices':selected,'weights':[1.0 if source[i]==4 else .5 for i in selected],'pivot':[0,0,0]}
    write_json(OUT/'regions.json',{'schema_version':'1.0','topology_id':topology,'vertex_count':n,'source_vertex_ids':source,'regions':mask})
    write_json(OUT/'manifest.json',{'schema_version':'1.0','job_id':'synthetic-fixture','backend_id':'synthetic-only','model_url':'synthetic.glb','topology_id':topology,'coordinate_system':'Y_UP_Z_FORWARD_METERS','scale':{'meters_per_unit':1,'method':'synthetic_nominal','absolute_verified':False},'regions_url':'regions.json','quality_warnings':['SYNTHETIC TEST ONLY — not a human face or clinical model'],'timings_ms':{},'synthetic':True,'mesh_node':0,'mesh_primitive':0,'framing':{'target':[0,0,0],'distance_m':.3}})
    write_json(OUT/'changes.json',{'schema_version':'1.0','topology_id':topology,'applied':{k:0 for k in TOOLS}})

if __name__=='__main__': make()
