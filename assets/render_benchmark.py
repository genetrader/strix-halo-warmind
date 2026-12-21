from pathlib import Path
from playwright.sync_api import sync_playwright
import json
root=Path(__file__).resolve().parents[1]
m=json.loads((root/'runtime/results-1701.json').read_text())
def cached(k):
 n,t=m['cached_reference']['rates'][k]
 return f'{n/t:,.2f}'
def rate(k):
 n,t=m['rates'][k]
 return f'{n/t:,.2f}'
h="""<!doctype html><style>
*{box-sizing:border-box}body{margin:0;color:#eff6ff;background:#07111f;font-family:'Segoe UI';width:1280px}
main{position:relative;padding:40px 54px 32px;background:radial-gradient(ellipse at 90% 0%,#17384d,transparent 50%),linear-gradient(120deg,#091725,#0a1020);overflow:hidden}
header{border-bottom:1px solid #34465a;padding-bottom:30px;position:relative}
.tag, .label, .small{font: bold 18px Consolas;letter-spacing:1.4px;text-transform:uppercase;color:#67e9d0}
h1{margin:8px 0 3px;font-size:60px;letter-spacing:-2px;line-height:1.17}h1 span{color:#96a9cb;font-weight:400}
.sub{font-size:22px;color:#cad6e7}
svg{position:absolute;right:0;top:-6px}
.content{display:grid;grid-template-columns:42% auto;padding:32px 0 34px;align-items:center}
.label{color:#ccdbf0;font-size:19px}
.number{font-size:97px;letter-spacing:-5px;font-weight:700;color:#6aefd6;line-height:1.22;margin-top:10px}
.note{font-size:20px;color:#afc2d9;line-height:1.5}
.chart{border-left:1px solid #34465a;padding-left:40px}
.caption{display:flex;justify-content:space-between;align-items:center}
.key{font-size:18px;color:#d4deef}
i{display:inline-block;width:13px;height:13px;margin:0 8px 0 15px;border-radius:3px}
.c0{background:#61ddce}.c1{background:#af9bff}
.bars{display:grid;grid-template-columns:142px auto;align-items:center;margin-top:20px}
.bars span{font-weight:600;font-size:21px;line-height:1.24}.line{display:flex;align-items:center;height:33px}
.line div{height:17px;border-radius:2px}.line strong{font:bold 24px Consolas;margin-left:14px}
footer{padding-top:23px;border-top:1px solid #34465a;display:flex;align-items:center;gap:23px}
footer b{font-size:37px;letter-spacing:-1px;color:#68ecd3}
footer .note{font-size:18px}.fine{font-size:17px;color:#a8bbd4;margin-top:18px}
</style><main><header><div class="tag">Strix Halo &nbsp; / &nbsp; Three-node hybrid &nbsp; / &nbsp; TP3 experiments</div>
<h1>Warmind <span>1214</span></h1><div class="sub">3 × 128 GB &nbsp; · &nbsp; Native mixed precision &nbsp; · &nbsp; USB4</div>
<svg viewBox="0 0 470 160" width="470" height="160">
<defs><g id="box">
<path d="M-56 0L0 26L56 0V26L0 52L-56 26Z" fill="#101d33" stroke="#7698ba" stroke-width="1.7"/>
<path d="M-56 0L0 -26L56 0L0 26Z" fill="#24465d" stroke="#9dbbd6" stroke-width="1.6"/>
<path d="M-30 0L0 -14L30 0L0 14Z" fill="none" stroke="#5fe4d2" stroke-width="1.5"/>
<path d="M-17 0L0 -8L17 0L0 8Z" fill="#5fe4d2"/>
<path d="M0 26V52M-48 13L-12 30M-48 19L-12 36" fill="none" stroke="#61829e" stroke-width="2"/>
<path d="M12 30L23 25M31 21L42 16" stroke="#67eed3" stroke-width="4"/></g></defs>
<path d="M68 76H404" stroke="#60ddd1" stroke-width="4" stroke-dasharray="7 4"/>
"""
for x,label in [(64,'M5'),(235,'EVO X2'),(406,'M5')]:
 h+=f'<use href="#box" x="{x}" y="59"/><text x="{x}" y="142" font-family="Consolas" font-size="18" text-anchor="middle" fill="#c4d4eb">{label}</text>'
h+='''</svg></header>
<style>
.content{grid-template-columns:36% 64%;padding:28px 0 30px}
.number{font-size:89px;letter-spacing:-4px}
.chart{padding-left:32px}
.rates{display:grid;grid-template-columns:1.2fr 1fr 1fr;align-items:center;row-gap:10px;column-gap:16px}
.val{display:flex;gap:12px;align-items:center;font:bold 25px Consolas}
.val span{display:block;height:12px;border-radius:2px}
.ctx{color:#b2c7da;font:bold 17px Consolas;text-transform:uppercase;letter-spacing:1px;border-top:1px solid #2b4056;padding-top:14px;margin-top:6px;grid-column:1/-1}
.cap{font:bold 18px Consolas;letter-spacing:.5px}
.name{font-size:20px;color:#dee9f4}
footer{display:block;padding-top:19px}
</style>
<div class="content"><div><div class="label">Cold prefill · 1701</div><div class="number">'''+rate('cold')+'''</div><div class="note">tokens/s<br>262,066 uncached tokens</div></div>
<div class="chart"><div class="rates"><div class="cap">DECODE · TOK/S</div><div class="cap" style="color:#61ddce">1701 · FRESH</div><div class="cap" style="color:#bbaaff">1704 · CACHED</div>'''
for key,label in [('short','Short context'),('long','262K context')]:
 h+=f'<div class="ctx">{label}</div>'
 for k,name in [('solo','Single stream'),('three','3 streams total')]:
  h+=f'<div class="name">{name}</div>'
  for i,fn in enumerate([rate,cached]):
   v=fn(key+'_'+k)
   h+=f'<div class="val"><span class="c{i}" style="width:{float(v)*1.33}px"></span>{v}</div>'
h+='''</div></div></div><footer>
<div class="note" style="font-size:18px">1701 processed a new prompt. 1704 reused checkpoints. Active rates exclude setup, replay and drain.</div>
<div style="font: bold 17px Consolas;color:#cfdfef;margin-top:14px">WARMIND · Joshua Cartu (jcartu) &nbsp; / &nbsp; Base · DeepSeek &nbsp; / &nbsp; Engine · hyukudan &amp; contributors</div>
</footer></main>'''
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',headless=True)
 page=b.new_page(viewport={'width':1280,'height':800},device_scale_factor=2)
 page.set_content(h)
 assert page.evaluate("Array.from(document.querySelectorAll('.val')).every(el => el.scrollWidth <= el.clientWidth && el.querySelector('span').offsetWidth > 0)")
 page.locator('main').screenshot(path=str(root/'assets/warmind-1701.png'))
 b.close()
