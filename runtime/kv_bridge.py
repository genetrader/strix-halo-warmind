"""Split the two native cache partitions into reusable history and exact new rows."""

RING=128*528
def fields(side,start,end):
 if side not in ('left','right') or not (1024<=start<end<=262138 and start%2==0):raise ValueError('layout')
 if side=='left':yield 4*start,4*end,False
 for layer in (range(2,11) if side=='left' else range(11,40)):
  yield RING,RING,True
  if layer in (2,8,14,20):
   r=1 if layer==20 else 2
   for width in (288,68):
    yield start//r*width,end//r*width,False
   if r==2 and end%2:yield 0,4096,False
def length(side,start,end):
 return tuple(map(sum,zip(*((n,m,m if ring else m-n) for n,m,ring in fields(side,start,end)))))
def transform(side,base,buf,start,end,*,restore):
 nb,nl,nd=length(side,start,end)
 if len(base)!=nb or len(buf)!=(nd if restore else nl):raise ValueError('size')
 a=b=0
 base,buf=memoryview(base),memoryview(buf)
 result=bytearray()
 for n,m,ring in fields(side,start,end):
  shared=0 if ring else n
  if restore:
   result.extend(base[a:a+shared])
  elif shared:
   if base[a:a+n]!=buf[b:b+n]:raise ValueError(('history mismatch',side,a))
   b+=n
  result.extend(buf[b:b+m-shared])
  a+=n;b+=m-shared
 if a!=len(base) or b!=len(buf) or len(result)!=(nl if restore else nd):raise ValueError('row boundaries')
 return result
"""Content-addressed prefix selection for native TP3, uint32 LE token IDs."""
import hashlib,json,re,struct
from dataclasses import dataclass,asdict
from pathlib import Path
FORMAT='warmind1214-native-tp3-front728-draft708-tail748-v1'
def sha(b):return hashlib.sha256(b).hexdigest()
@dataclass(frozen=True)
class Prefix:
 schema:str
 start:int
 end:int
 key:str
 parent:str
 sequence:int
 prefix_hash:str
 merged_hash:str
 front_hash:str
 draft_hash:str
 def __post_init__(self):
  if self.schema!=FORMAT:raise ValueError('incompatible weights or layout')
  for h in (self.key,self.parent,self.prefix_hash,self.merged_hash,self.front_hash,self.draft_hash):
   if type(h)!=str or not re.fullmatch('[0-9a-f]{64}',h):raise ValueError('invalid digest')
  if any(type(n)!=int for n in (self.start,self.end,self.sequence)) or not (1024<=self.start<self.end<=262138 and self.start%2==0 and 1<=self.sequence<2**31):raise ValueError('invalid range')
 @property
 def path(self):return 'job453-'+self.parent
 def part(self,r):
  if type(r)!=int or r not in range(3):raise ValueError('rank')
  return f'{self.path}.delta748.{self.sequence}.{self.end}.{r}'
 @property
 def size(self):return self.end*4+38*128*528+356*(3*(self.end//2)+self.end)+12288*(self.end%2)
 @property
 def delta_size(self):return self.size-894*self.start
 def env(self):
  return ' '.join(f'KV756_{k.upper()}={v}' for k,v in asdict(self).items() if k!='schema')
class Catalog:
 def __init__(self,entries):
  self.by_length={}
  for item in entries:
   bucket=self.by_length.setdefault(item.end,{})
   if item.key in bucket:raise ValueError('ambiguous prefix')
   bucket[item.key]=item
 @classmethod
 def read(cls,path):
  return cls(Prefix(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip())
 def lookup(self,data):
  if type(data)!=bytes or len(data)%4 or len(data)>4*262144:raise ValueError('token bytes')
  view=memoryview(data)
  h=hashlib.sha256();off=0;match=None
  for length in sorted(self.by_length):
   stop=4*length
   if stop>=len(view):break
   h.update(view[off:stop]);off=stop
   item=self.by_length[length].get(h.hexdigest())
   if item:match=item
  if match is None:return None
  tail=tuple(x[0] for x in struct.iter_unpack('<I',view[match.end*4:]))
  if any(x>=129280 for x in tail):raise ValueError('token')
  return match,tail


def pack(ids):
 return struct.pack("<%dI"%len(ids),*ids)
