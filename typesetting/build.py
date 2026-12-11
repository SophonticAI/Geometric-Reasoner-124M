from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit
import argparse
import hashlib
import json
import re
import shutil
import subprocess

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PUBLIC_TITLE = 'Sophontic’s Geometric Reasoner'
EDITION_STEM = 'Geometric-Reasoner-124M'

repo = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description='Build the collected edition from the Markdown sources.')
parser.add_argument('--work-dir', type=Path, required=True)
parser.add_argument('--formats', choices=['docx','latex','both'], default='both')
parser.add_argument('--compile-pdf', action='store_true', help='Compile the LaTeX edition with Tectonic.')
args = parser.parse_args()
if args.compile_pdf and args.formats == 'docx':
    parser.error('--compile-pdf requires LaTeX output')
stage = args.work_dir.resolve()
stage.mkdir(parents=True, exist_ok=True)
pandoc = 'pandoc'
serif = 'Times New Roman'
mono = 'Menlo'
files = sorted((repo/'manuscripts').glob('*.md'), key=lambda p: int(p.name.split('.')[0]))
assert [int(p.name.split('.')[0]) for p in files] == list(range(1,15))
files = [repo/'bookends/foreword.md',repo/'bookends/introduction.md'] + files
files.extend([repo/'supplements/14-methods-and-preregistration.md',repo/'bookends/postscript.md'])
reader = 'gfm+implicit_figures'

def nodes(obj):
    if isinstance(obj, dict):
        if 't' in obj:
            yield obj
        for item in obj.values():
            yield from nodes(item)
    elif isinstance(obj, list):
        for item in obj:
            yield from nodes(item)

def words(text):
    return [{'t':'Space'} if part == ' ' else {'t':'Str','c':part}
            for part in re.findall(r'[^ ]+| ', text)]

def para(text):
    return {'t':'Para','c':words(text)}

def styled(name, blocks):
    return {'t':'Div','c':[['',[],[['custom-style',name]]],blocks]}

def heading(text, anchor):
    return {'t':'Header','c':[1,[anchor,[],[]],words(text)]}

parts = {}
anchors = {}
entries = []
equations = {
    '∇_h L = W^T ∇_logit L': r'\nabla_h L = W^{\mathsf T}\nabla_{\mathrm{logit}}L',
    '∇_h L_binary = (∂L/∂z) · w': r'\nabla_h L_{\mathrm{binary}} = \frac{\partial L}{\partial z}\,w',
    'ρ_{k+1} = argmin_ρ { F(ρ) + (1/2τ) W_2²(ρ, ρ_k) }': r'\rho_{k+1}=\operatorname*{argmin}_{\rho}\left\{F(\rho)+\frac{1}{2\tau}W_2^2(\rho,\rho_k)\right\}',
    'F[p] = E_p[L] + T · H[p].': r'F[p]=\mathbb{E}_p[L]+T\,H[p].',
    'dθ = −∇L(θ) dt + √(η/B) Σ(θ)^(1/2) dW_t.': r'd\theta=-\nabla L(\theta)\,dt+\sqrt{\eta/B}\,\Sigma(\theta)^{1/2}\,dW_t.',
    'H_θ = E_x [ J_h(x)^T · H_h(x) · J_h(x) ] + E_x [ (∂L/∂h)(x) · ∂²h(x)/∂θ² ].': r'H_\theta=\mathbb{E}_x\left[J_h(x)^{\mathsf T}H_h(x)J_h(x)\right]+\mathbb{E}_x\left[\frac{\partial L}{\partial h}(x)\,\frac{\partial^2h(x)}{\partial\theta^2}\right].',
    'dL_k/dt = −g_k · d = −||g_k||² − g_k · ∇L_{k+1} ≤ 0.': r'\frac{dL_k}{dt}=-g_k\cdot d=-\lVert g_k\rVert^2-g_k\cdot\nabla L_{k+1}\leq 0.',
    'L_k(θ − ηd) ≤ L_k(θ) − η g_k · d + (βη²/2)||d||².': r'L_k(\theta-\eta d)\leq L_k(\theta)-\eta\,g_k\cdot d+\frac{\beta\eta^2}{2}\lVert d\rVert^2.',
    'F[p; ψ] = E_p[L_α] + T ∫ p log p dθ.': r'F[p;\psi]=\mathbb{E}_p[L_\alpha]+T\int p\log p\,d\theta.',
    'dθ_t = −∇L_α(θ_t) dt + √(2T) dW_t': r'd\theta_t=-\nabla L_\alpha(\theta_t)\,dt+\sqrt{2T}\,dW_t',
    'p_{n+1} = argmin_p { F[p; ψ] + (1 / 2τ_n) · W₂²(p, p_n) }.       (*)': r'p_{n+1}=\operatorname*{argmin}_p\left\{F[p;\psi]+\frac{1}{2\tau_n}W_2^2(p,p_n)\right\}.\qquad(*)',
    '∂_t p = ∇·(p∇L_α) + T Δp.': r'\partial_t p=\nabla\!\cdot(p\nabla L_\alpha)+T\Delta p.',
    'd²((p₁, ψ₁), (p₂, ψ₂)) = W₂²(p₁, p₂) + λ · ||ψ₁ − ψ₂||²_Ψ': r'd^2((p_1,\psi_1),(p_2,\psi_2))=W_2^2(p_1,p_2)+\lambda\lVert\psi_1-\psi_2\rVert_\Psi^2',
    '(p_{n+1}, ψ_{n+1}) = argmin_{(p, ψ)} { F[p; ψ] + (1 / 2τ) · d²((p, ψ), (p_n, ψ_n)) },': r'(p_{n+1},\psi_{n+1})=\operatorname*{argmin}_{(p,\psi)}\left\{F[p;\psi]+\frac{1}{2\tau}d^2((p,\psi),(p_n,\psi_n))\right\},',
}
equations.update({'V_n(r) = (π^(n/2) · r^n) / Γ(n/2 + 1)': 'V_n(r)=\\frac{\\pi^{n/2}\\,r^n}{\\Gamma(n/2+1)}', 'η(f) = D_acc(f) / D_amb(f) = D_acc(f) / L': '\\eta(f)=\\frac{D_{\\mathrm{acc}}(f)}{D_{\\mathrm{amb}}(f)}=\\frac{D_{\\mathrm{acc}}(f)}{L}', 'η(latent) / η(pixel) = (N / L) × (A_lat / A_pix)': '\\frac{\\eta(\\mathrm{latent})}{\\eta(\\mathrm{pixel})}=\\frac{N}{L}\\,\\frac{A_{\\mathrm{lat}}}{A_{\\mathrm{pix}}}', 'D_amb(pixel) / L* → D_amb(pixel) / d_int': '\\frac{D_{\\mathrm{amb}}(\\mathrm{pixel})}{L^{*}}\\ \\longrightarrow\\ \\frac{D_{\\mathrm{amb}}(\\mathrm{pixel})}{d_{\\mathrm{int}}}', 'C* = N / d_int\nΔD_acc = d_int − A_pix\nC* = N / (A_pix + ΔD_acc)': '\\begin{aligned} C^{*}&=\\frac{N}{d_{\\mathrm{int}}}\\\\ \\Delta D_{\\mathrm{acc}}&=d_{\\mathrm{int}}-A_{\\mathrm{pix}}\\\\ C^{*}&=\\frac{N}{A_{\\mathrm{pix}}+\\Delta D_{\\mathrm{acc}}}\\end{aligned}', 'flip_rate(shuffled_pairs) ≤ flip_rate(unshuffled_pairs)\n                            + 2pp tolerance': '\\mathrm{flip\\ rate}(\\mathrm{shuffled\\ pairs})\\leq\\mathrm{flip\\ rate}(\\mathrm{unshuffled\\ pairs})+2\\text{ percentage points}', 'score_i = f(h_answer, option_i)\nL_total = L_lm + lambda_match * CE(score_i, gold_i)': '\\begin{aligned}\\mathrm{score}_i &= f(h_{\\mathrm{answer}},\\mathrm{option}_i)\\\\ L_{\\mathrm{total}} &=L_{\\mathrm{lm}}+\\lambda_{\\mathrm{match}}\\,\\mathrm{CE}(\\mathrm{score}_i,\\mathrm{gold}_i)\\end{aligned}', 'L_total = L_lm + L_mlp\nL_lm    = mean CE(lm_head(h_t), input_{t+1}) over t in {0, ..., N-2} \\ {N-2}\nL_mlp   = CE(mlp(h_{N-2}), label_TF)': '\\begin{aligned}L_{\\mathrm{total}}&=L_{\\mathrm{lm}}+L_{\\mathrm{mlp}}\\\\L_{\\mathrm{lm}}&=\\underset{0\\le t<N-2}{\\mathrm{mean}}\\ \\mathrm{CE}\\bigl(\\mathrm{lm\\_head}(h_t),\\mathrm{input}_{t+1}\\bigr)\\\\ L_{\\mathrm{mlp}}&=\\mathrm{CE}\\bigl(\\mathrm{mlp}(h_{N-2}),\\mathrm{label}_{\\mathrm{TF}}\\bigr)\\end{aligned}'})
INLINE_MATH = {'Σ_total = Σ_t π_t Σ_t + Σ_t π_t(ḡ_t − ḡ)(ḡ_t − ḡ)^T': '\\Sigma_{\\mathrm{total}}=\\sum_t\\pi_t\\Sigma_t+\\sum_t\\pi_t(\\bar g_t-\\bar g)(\\bar g_t-\\bar g)^{\\mathsf T}', 'E_x[J_h(x)^T H_h(x) J_h(x)]': '\\mathbb{E}_x[J_h(x)^{\\mathsf T}H_h(x)J_h(x)]', '−log(p_True + p_False)': '-\\log(p_{\\mathrm{True}}+p_{\\mathrm{False}})', 'W^T(p − e_y)': 'W^{\\mathsf T}(p-e_y)', '∇_h L_binary = (∂L/∂z) · w': '\\nabla_h L_{\\mathrm{binary}}=(\\partial L/\\partial z)\\,w', '{w_1, ..., w_6}': '\\{w_1,\\ldots,w_6\\}', 'w^T h': 'w^{\\mathsf T}h', 'W^T': 'W^{\\mathsf T}', 'ℝ^(V×768)': '\\mathbb{R}^{V\\times768}', 'ℝ^(768×V)': '\\mathbb{R}^{768\\times V}', 'ℝ^786,432': '\\mathbb{R}^{786{,}432}', 'ℝ^16,384': '\\mathbb{R}^{16{,}384}', 'ĝ_B': '\\hat g_B', 'π_t': '\\pi_t', 'ḡ_t': '\\bar g_t', 'Σ_t': '\\Sigma_t', '∂L/∂h': '\\partial L/\\partial h', '∇L_{k+1}': '\\nabla L_{k+1}', '∇L_k': '\\nabla L_k', '−η∇L': '-\\eta\\nabla L', 'L_{k+1}': 'L_{k+1}', 'L_k': 'L_k', 'e_y': 'e_y', 'ΔD_acc': '\\Delta D_{\\mathrm{acc}}', 'C*': 'C^{*}', 'L*': 'L^{*}', 'ℝ^768': '\\mathbb{R}^{768}', 'ℝ^4096': '\\mathbb{R}^{4096}', 'ℝ^N': '\\mathbb{R}^{N}', 'ℝ^L': '\\mathbb{R}^{L}', 'ℝ^d': '\\mathbb{R}^{d}', 'ℝ^V': '\\mathbb{R}^{V}', 'R^768': '\\mathbb{R}^{768}', 'D_acc': 'D_{\\mathrm{acc}}', 'D_amb': 'D_{\\mathrm{amb}}', 'd_int': 'd_{\\mathrm{int}}', 'A_pix': 'A_{\\mathrm{pix}}', 'A_lat': 'A_{\\mathrm{lat}}', 'h_answer': 'h_{\\mathrm{answer}}', 'h_null': 'h_{\\mathrm{null}}', 'h_w': 'h_{w}'}

def typeset_markdown(path):
    text = path.read_text()
    if path.parent.name != 'manuscripts' or int(path.name.split('.')[0]) not in (3, 4, 6, 7):
        return text
    # Protect code, destinations, existing math, and indented display equations.
    protected = r'(?ms:^```.*?^```[^\n]*)|`[^`\n]*`|\x24\x24[\s\S]*?\x24\x24|\x5d\x28[^)\n]*\x29|(?m:^    [^\n]*)'
    keys = sorted(INLINE_MATH, key=len, reverse=True)
    tokens = r'(?<![\w_])(?:' + '|'.join(re.escape(k) for k in keys) + r')(?![\w_])'
    return re.sub('(' + protected + ')|(' + tokens + ')',
                  lambda m: m[1] if m[1] is not None else '$' + INLINE_MATH[m[2]] + '$',text)

for path in files:
    # GFM treats pairs of currency amounts as inline mathematics. These papers use
    # dollar signs for prices and use code blocks for any displayed expressions.
    source_reader = reader
    if path.parent.name == 'manuscripts' and int(path.name.split('.')[0]) in (9, 10, 11, 12, 13):
        source_reader += '-tex_math_dollars'
    source_text = typeset_markdown(path)
    digest = hashlib.sha256(source_text.encode() + source_reader.encode()).hexdigest()
    cache = stage/(digest+'.json')
    if cache.is_file():
        parsed = json.loads(cache.read_text())
    else:
        parsed = json.loads(subprocess.check_output([pandoc,'-f',source_reader,'-t','json'], input=source_text.encode()))
        cache.write_text(json.dumps(parsed,ensure_ascii=False))
    for node in nodes(parsed['blocks']):
        if node['t']=='CodeBlock' and node['c'][1] in equations:
            formula = equations[node['c'][1]]
            node.clear()
            node.update({'t':'Para','c':[{'t':'Math','c':[{'t':'DisplayMath'},formula]}]})
    title = parsed['blocks'][0]
    assert title['t'] == 'Header' and title['c'][0] == 1, path
    number = int(path.name.split('.')[0]) if path.parent.name=='manuscripts' else None
    if number:
        prefix = f'paper_{number:02d}'
        label = f'Paper {number}'
        contents_label = label+'  '+path.read_text().splitlines()[0][2:]
    else:
        prefix = 'paper_14_supplement' if path.parent.name=='supplements' else 'series_'+path.stem
        contents_label = {'foreword':'Foreword','introduction':'Introduction','postscript':'Postscript'}.get(path.stem,'Paper 14 Supplement')
    entries.append((contents_label,prefix))
    file_anchors = {'':prefix}
    for node in nodes(parsed['blocks']):
        if node['t'] in ('Header','CodeBlock','Div','Span','Table','Figure'):
            index = 1 if node['t'] == 'Header' else 0
            attr = node['c'][index]
            if isinstance(attr,list) and len(attr)==3 and attr[0]:
                old = attr[0]
                attr[0] = prefix if node is title else prefix+'_'+old
                file_anchors[old] = attr[0]
    title['c'][1][0] = prefix
    if number:
        title['c'][2] = words(label) + [{'t':'LineBreak'}] + title['c'][2]
    parts[path] = parsed
    anchors[path] = file_anchors

local_links = []
images = []
missing_fragments = []
for path, parsed in parts.items():
    for node in nodes(parsed['blocks']):
        if node['t'] not in ('Image','Link'):
            continue
        target = node['c'][2]
        url = urlsplit(target[0])
        if url.scheme or url.netloc:
            continue
        related = (path.parent/unquote(url.path)).resolve() if url.path else path
        if node['t'] == 'Image':
            assert related.is_file(), (path,target[0])
            images.append(related.name)
            target[0] = str(related)
            continue
        if related in anchors:
            fragment = unquote(url.fragment)
            if fragment not in anchors[related]:
                missing_fragments.append((path.name,target[0]))
            destination = anchors[related].get(fragment,anchors[related][''])
            target[0] = '#'+destination
            local_links.append(destination)
        elif related.is_file() and related.is_relative_to(repo):
            target[0] = 'https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/v1.0.0/' + related.relative_to(repo).as_posix()

blocks = [styled('Contents Title',[para('Contents')])]
for title, destination in entries:
    link = {'t':'Link','c':[['',[],[]],words(title),['#'+destination,'']]}
    blocks.append(styled('Contents Entry',[{'t':'Para','c':[link]}]))
for path in files:
    blocks.extend(parts[path]['blocks'])

def meta(text):
    return {'t':'MetaInlines','c':words(text)}

book = {
    'pandoc-api-version': next(iter(parts.values()))['pandoc-api-version'],
    'meta': {'title':meta(PUBLIC_TITLE), 'author':{'t':'MetaList','c':[meta('Julian D. Michels')]}, 'date':meta('2026'), 'lang':meta('en-GB')},
    'blocks':blocks,
}
inventory = Counter(node['t'] for node in nodes(blocks))
(stage/'inventory.json').write_text(json.dumps({'nodes':inventory,'images':images,'internal_links':len(local_links),'fragment_fallbacks':missing_fragments,'contents':entries},indent=2)+'\n')
(stage/'book.json').write_text(json.dumps(book,ensure_ascii=False))

if args.formats in ('latex','both'):
    import copy
    latex_book = copy.deepcopy(book)
    latex_book['blocks'] = latex_book['blocks'][len(entries)+1:]
    for node in nodes(latex_book['blocks']):
        if node['t']=='Image':
            source = Path(node['c'][2][0])
            target = Path('figures')/source.name
            (stage/target).parent.mkdir(exist_ok=True)
            shutil.copyfile(source,stage/target)
            node['c'][2][0] = target.as_posix()
    # Longtable's default natural-width columns can place evidence off the page.
    # Give every column a wrapping width based on its typical cell length.
    for table in [n for n in nodes(latex_book['blocks']) if n['t']=='Table']:
        _, _, specs, head, bodies, foot = table['c']
        count = len(specs)
        rows = head[1] + [row for body in bodies for row in body[2]+body[3]] + foot[1]
        lengths = [[] for _ in specs]
        for _, cells in rows:
            col = 0
            for _, _, _, span, contents in cells:
                total = sum(len(n['c']) if n['t']=='Str' else len(n['c'][1]) if n['t']=='Code' else 1
                            for n in nodes(contents) if n['t'] in ('Str','Code','Space'))
                for i in range(col,min(col+span,count)):
                    lengths[i].append(total/span)
                col += span
        def weight(col):
            size = sorted(col)[int(.85*(len(col)-1))] if col else 8
            return max(3.4,min(15,(size+1)**.51))
        weights = [weight(col) for col in lengths]
        for spec, w in zip(specs,weights):
            spec[1] = {'t':'ColWidth','c':w/sum(weights)}

    def line_breaks(obj, in_table=False):
        if isinstance(obj,dict):
            for val in obj.values():
                line_breaks(val,in_table or obj.get('t')=='Table')
        elif isinstance(obj,list):
            # Use zero-width break opportunities to wrap literal tokens, including hashes.
            result = []
            for item in obj:
                if isinstance(item,dict) and item.get('t') in ('Code','Str'):
                    is_code = item['t']=='Code'
                    value = item['c'][1] if is_code else item['c']
                    size = (4 if is_code else 7) if in_table else 8
                    wrap = (is_code and len(value)>(size if in_table else 12)) or (in_table and len(value)>7 and not value.isalpha())
                    if wrap:
                        for token in re.findall(r'\s+|\S+',value):
                            for i in range(0,len(token),size):
                                if i or (is_code and token.isspace()):
                                    result.append({'t':'RawInline','c':['latex',r'\allowbreak{}']})
                                piece = token[i:i+size]
                                result.append({'t':item['t'],'c':[item['c'][0],piece] if is_code else piece})
                        continue
                line_breaks(item,in_table)
                result.append(item)
            obj[:] = result
    line_breaks(latex_book['blocks'])

    def wide_tables(blocks):
        for block in blocks:
            if block['t']=='Table' and len(block['c'][2])>=10:
                yield {'t':'RawBlock','c':['latex',r'\begin{landscape}']}
                yield block
                yield {'t':'RawBlock','c':['latex',r'\end{landscape}']}
            else:
                yield block
    latex_book['blocks'] = list(wide_tables(latex_book['blocks']))
    (stage/'latex-book.json').write_text(json.dumps(latex_book,ensure_ascii=False))
    subprocess.run([pandoc,'-f','json','-t','latex','--standalone','--top-level-division=chapter',
                    '--toc','--toc-depth=1','--syntax-highlighting=none',
                    '-V','documentclass=report','-V','fontsize=11pt','-V','papersize=a4',
                    '-V','geometry:margin=21mm','-V','mainfont=STIXGeneral',
                    '-V','monofont=Menlo','-V','colorlinks=true','-V','linkcolor=black',
                    '-V','urlcolor=blue!35!black','-H',str(repo/'typesetting/preamble.tex'),
                    str(stage/'latex-book.json'),'-o',str(stage/f'{EDITION_STEM}.tex')],check=True)
    tex_path = stage/f'{EDITION_STEM}.tex'
    tex = tex_path.read_text()
    tex = tex.replace(r'>{\raggedright\arraybackslash}p',r'>{\RaggedRight\arraybackslash}p')
    tex = tex.replace('\\maketitle\n',r'\hypersetup{pageanchor=false}'+'\n'+r'\maketitle'+'\n'+r'\pagenumbering{roman}'+'\n'+r'\hypersetup{pageanchor=true}'+'\n',1)
    tex = re.sub(r'\\chapter\{(\\texorpdfstring\{Paper (\d+)\\\\\s+[^{}]*?\}\{(Paper \d+ [^{}]*?)\})\}(\\label\{paper_\d+\})',
                 lambda match: (r'\clearpage\pagenumbering{arabic}'+'\n' if match[2]=='1' else '')
                 +r'\chapter['+match[3].replace('Paper '+match[2]+' ','Paper '+match[2]+'. ',1)+']{'+match[1]+'}'+match[4],tex)
    for key, title in (('foreword','Foreword'),('introduction','Introduction'),('postscript','Postscript')):
        tex = re.sub(r'\\chapter\{([^{}]*)\}\\label\{series_'+key+r'\}',
                     lambda match: r'\chapter['+title+']{'+match[1]+r'}\label{series_'+key+'}',tex,count=1)
    tex_path.write_text(tex)
    if args.compile_pdf:
        subprocess.run(['tectonic','--untrusted','--keep-logs',tex_path.name],cwd=stage,check=True)

if args.formats == 'latex':
    print('LaTeX source generated from',len(files),'Markdown sources.')
    raise SystemExit(0)

subprocess.run([pandoc,'-f','json','-t','docx',str(stage/'book.json'),'-o',str(stage/'converted.docx')],check=True)

doc = Document(stage/'converted.docx')
section = doc.sections[0]
section.page_width = Inches(8.2677)
section.page_height = Inches(11.6929)
section.left_margin = section.right_margin = Inches(.77)
section.top_margin = Inches(.72)
section.bottom_margin = Inches(.74)
section.footer_distance = Inches(.34)
section.different_first_page_header_footer = True
width = section.page_width-section.left_margin-section.right_margin

def element(tag, **attrs):
    node = OxmlElement(tag)
    for name,value in attrs.items():
        node.set(qn('w:'+name),str(value))
    return node

def style(name, size, *, font=serif, bold=False, before=0, after=0, line=1.09):
    styles = doc.styles
    s = styles[name] if name in styles else styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    s.font.name = font
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = RGBColor(0,0,0)
    f = s.paragraph_format
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    f.line_spacing = line
    f.widow_control = True
    for border in s.element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)
    return s

style('Normal',11,after=5)
for name in ('Body Text','First Paragraph','Compact'):
    style(name,11,after=5)
for level in range(1,10):
    s = style(f'Heading {level}',23 if level==1 else 14 if level==2 else 11.5,
              bold=True,before=12 if level>1 else 0,after=5 if level>1 else 12)
    s.paragraph_format.keep_with_next = True
    s.paragraph_format.keep_together = True
    s.paragraph_format.page_break_before = level==1
title_style = style('Title',36,bold=True,before=156,after=19,line=1.02)
title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
for name,size in [('Author',17),('Date',12)]:
    s=style(name,size,after=8)
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
contents_title=style('Contents Title',23,bold=True,after=15)
contents_title.paragraph_format.page_break_before=True
contents_title.paragraph_format.keep_with_next=True
contents_entry=style('Contents Entry',10.7,after=4,line=1.02)
contents_entry.paragraph_format.right_indent=Inches(.24)
contents_entry.paragraph_format.tab_stops.add_tab_stop(width-Inches(.03),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
contents_entry.paragraph_format.keep_together=True
placeholder=style('Bookend Placeholder',11,after=5)
placeholder.font.italic=True
placeholder.font.color.rgb=RGBColor.from_string('595959')
style('Caption',9.3,before=4,after=9,line=1.03)
style('Image Caption',9.3,before=4,after=9,line=1.03)
style('Source Code',8.5,font=mono,before=3,after=6,line=1.08).paragraph_format.keep_together=False
style('Table Text',9.4,after=1.5,line=1.03)
if 'Verbatim Char' in doc.styles:
    doc.styles['Verbatim Char'].font.name=mono
    doc.styles['Verbatim Char'].font.size=Pt(9.1)
if 'Hyperlink' in doc.styles:
    doc.styles['Hyperlink'].font.color.rgb=RGBColor.from_string('164363')

def field(paragraph,instruction,display):
    value=element('w:fldSimple',instr=instruction)
    run=element('w:r')
    run.append(element('w:t'))
    run[-1].text=display
    value.append(run)
    paragraph._p.append(value)

footer=section.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
style('Footer',9)
footer.style='Footer'
field(footer,'PAGE','1')
doc.settings.element.append(element('w:updateFields',val='true'))

for paragraph in doc.paragraphs:
    if paragraph.style.name == 'Contents Entry':
        links=paragraph._p.xpath('./w:hyperlink')
        assert len(links)==1,paragraph.text
        target=links[0].get(qn('w:anchor'))
        for run in links[0].xpath('./w:r'):
            props=run.find(qn('w:rPr'))
            if props is None:
                props=element('w:rPr')
                run.insert(0,props)
            props.append(element('w:color',val='000000'))
            props.append(element('w:u',val='none'))
        paragraph.add_run('\t')
        field(paragraph,'PAGEREF '+target+' \\h','1')
    if paragraph.style.name == 'Heading 1' and paragraph.text.startswith('Paper ') and '\n' in paragraph.text:
        for run in paragraph.runs:
            if run.text.startswith('Paper ') and run.text.strip().split()[-1].isdigit():
                run.font.size=Pt(11)
                run.font.bold=False
                break
    if paragraph._p.xpath('.//w:drawing'):
        paragraph.paragraph_format.keep_with_next=True
        paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER

for shape in doc.inline_shapes:
    factor=min(1,(width-Inches(.15))/shape.width,Inches(7)/shape.height)
    if factor<1:
        shape.width=round(shape.width*factor)
        shape.height=round(shape.height*factor)

for table in doc.tables:
    count=len(table.columns)
    table.autofit=False
    table.alignment=WD_TABLE_ALIGNMENT.CENTER
    p=table._tbl.tblPr
    for old in list(p.xpath('./w:tblBorders|./w:tblCellMar')):
        p.remove(old)
    borders=element('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        borders.append(element('w:'+side,val='single',sz=4,color='D9D9D9'))
    p.append(borders)
    margins=element('w:tblCellMar')
    for side in ('top','bottom','left','right'):
        margins.append(element('w:'+side,w=55 if side in ('top','bottom') else 76,type='dxa'))
    p.append(margins)
    rows=[[cell.text.strip() for cell in row.cells] for row in table.rows]
    weights=[]
    numeric=[]
    for col in range(count):
        values=[r[col] for r in rows[1:] if col<len(r) and r[col]]
        header=rows[0][col] if col<len(rows[0]) else ''
        most_numeric=bool(values) and sum(bool(re.fullmatch(r'[0-9.% /+−–→<>≤≥~≈=×x*()a-zA-Z_-]{1,16}',v)) and any(c.isdigit() for c in v) for v in values)/len(values)>.6
        numeric.append(most_numeric)
        lengths=sorted(len(value) for value in values)
        representative=lengths[int(.8*(len(lengths)-1))] if lengths else len(header)
        weights.append(max(8,min(52, max(len(header)*.8, (representative+8)**.65*2.3))))
    widths=[round(width*w/sum(weights)) for w in weights]
    for column,span in zip(table.columns,widths):
        column.width=span
    for row_number,row in enumerate(table.rows):
        props=row._tr.get_or_add_trPr()
        if row_number==0:
            props.append(element('w:tblHeader',val='true'))
        if max((len(cell.text) for cell in row.cells),default=0)<550:
            props.append(element('w:cantSplit'))
        for col,cell in enumerate(row.cells):
            if col<len(widths):
                cell.width=widths[col]
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_number==0:
                cell._tc.get_or_add_tcPr().append(element('w:shd',fill='EBEFF2',val='clear'))
            for paragraph in cell.paragraphs:
                paragraph.style='Table Text'
                paragraph.paragraph_format.keep_with_next=False
                paragraph.paragraph_format.keep_together=False
                if col<len(numeric) and numeric[col]:
                    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    if row_number==0:
                        run.bold=True
                    run.font.size=Pt(8.5 if count>=9 else 9.4)

doc.core_properties.title=PUBLIC_TITLE
doc.core_properties.author='Julian D. Michels'
doc.core_properties.subject='Collected research papers'
doc.save(stage/f'{EDITION_STEM}.docx')
print('Manuscript blocks',dict(inventory))
print('Embedded figures',len(images),'cross-references',len(local_links),'fragment fallbacks',missing_fragments)
print('Tables',len(doc.tables),'native math',len(doc._element.xpath('.//m:oMath')))
