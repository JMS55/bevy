"""Add NonSemantic.Shader.DebugInfo.100 to naga SPIR-V built with -g (OpString/OpSource/OpLine), so Nsight's live
state works without the spirv-cross/glslang round trip (spirv-cross can't read the EXT hit object ops).
Emits: DebugSource (file + source text), DebugCompilationUnit, one DebugFunction per function (+ Definition, Scope
per block), DebugEntryPoint, and every OpLine as DebugLine. No variable info.
usage: add_debuginfo.py in.spv out.spv [entry]: with entry, keep only that entry point, renamed `main` (the
BEVY_RT_SPIRV_DIR passthrough hook's entry)."""
import struct, sys

data = open(sys.argv[1], 'rb').read()
w = list(struct.unpack('<%dI' % (len(data) // 4), data))
header, bound = w[:5], w[3]


def parse(words):
    out, i = [], 0
    while i < len(words):
        n = words[i] >> 16
        assert n, 'bad word count at %d' % i
        out.append(words[i:i + n]); i += n
    return out


insts = parse(w[5:])
op = lambda ins: ins[0] & 0xffff


def keep_entry(insts, name):
    keep = None
    for i in insts:
        if op(i) == 15 and decode_string(i[3:]) == name: keep = i[2]
    assert keep is not None, 'no entry point ' + name
    out = []
    for i in insts:
        if op(i) == 15:
            if i[2] != keep: continue
            nw = len(string_words(name))
            i = mk(15, i[1], i[2], *string_words('main'), *i[3 + nw:])
        elif op(i) in (16, 331) and i[1] != keep: continue
        out.append(i)
    return out


def mk(opcode, *ops):
    return [((len(ops) + 1) << 16) | opcode] + list(ops)


def string_words(s):
    b = s.encode() + b'\0'
    b += b'\0' * (-len(b) % 4)
    return list(struct.unpack('<%dI' % (len(b) // 4), b))


def decode_string(ws):
    return struct.pack('<%dI' % len(ws), *ws).split(b'\0')[0].decode()


def new_id():
    global bound
    bound += 1
    return bound - 1


OpExtension, OpExtInstImport, OpExtInst, OpString, OpSource, OpSourceContinued, OpName, OpLine, OpNoLine = 10, 11, 12, 7, 3, 2, 5, 8, 317
OpTypeVoid, OpTypeInt, OpConstant, OpFunction, OpFunctionEnd, OpLabel, OpVariable, OpPhi, OpEntryPoint = 19, 21, 43, 54, 56, 248, 59, 245, 15

if len(sys.argv) > 3: insts = keep_entry(insts, sys.argv[3])
names = {i[1]: decode_string(i[2:]) for i in insts if op(i) == OpName}
void = next((i[1] for i in insts if op(i) == OpTypeVoid), None)
uint = next((i[1] for i in insts if op(i) == OpTypeInt and i[2] == 32 and i[3] == 0), None)
entries = [(i[2], decode_string(i[3:])) for i in insts if op(i) == OpEntryPoint]

# naga's OpSource: file id + text (+ OpSourceContinued)
file_id, text = None, ''
for i in insts:
    if op(i) == OpSource and len(i) > 3:
        file_id = i[3]
        if len(i) > 4: text += decode_string(i[4:])
    elif op(i) == OpSourceContinued:
        text += decode_string(i[1:])
assert file_id, 'build with naga -g'

pre_types, new_types = [], []  # OpStrings for the debug section, types/constants/global debug before first function
if void is None:
    void = new_id(); new_types.append(mk(OpTypeVoid, void))
if uint is None:
    uint = new_id(); new_types.append(mk(OpTypeInt, uint, 32, 0))
consts = {}


def c(v):
    if v not in consts:
        consts[v] = new_id(); new_types.append(mk(OpConstant, uint, consts[v], v))
    return consts[v]


dbg = new_id()
D = dict(DebugInfoNone=0, DebugCompilationUnit=1, DebugTypeFunction=8, DebugFunction=20, DebugLexicalBlock=21,
         DebugScope=23, DebugNoScope=24, DebugLine=103, DebugNoLine=104, DebugSource=35, DebugFunctionDefinition=101,
         DebugEntryPoint=107, DebugSourceContinued=102)


def ext(name, *ops, result=None):
    rid = result if result is not None else new_id()
    return rid, mk(OpExtInst, void, rid, dbg, D[name], *ops)


# an instruction's word count is 16 bits: split the text, DebugSourceContinued for the rest
chunks = [text[k:k + 32000] for k in range(0, len(text), 32000)] or ['']
text_ids = []
for ch in chunks:
    text_ids.append(new_id()); pre_types.append(mk(OpString, text_ids[-1], *string_words(ch)))
global_dbg = []
src, ins = ext('DebugSource', file_id, text_ids[0]); global_dbg.append(ins)
for t in text_ids[1:]:
    global_dbg.append(ext('DebugSourceContinued', t)[1])
cu, ins = ext('DebugCompilationUnit', c(1), c(4), src, c(0)); global_dbg.append(ins)
fty, ins = ext('DebugTypeFunction', c(0), void); global_dbg.append(ins)

# first OpLine per function gives its line
out_funcs, fn_scope = [], {}
i0 = next(k for k, i in enumerate(insts) if op(i) == OpFunction)
head, body = insts[:i0], insts[i0:]
cur, first_line = None, {}
for i in body:
    if op(i) == OpFunction: cur = i[2]
    elif op(i) == OpLine and cur not in first_line: first_line[cur] = i[2]
for i in body:
    if op(i) == OpFunction:
        fid = i[2]; nm = names.get(fid, 'fn%d' % fid)
        sid = new_id(); pre_types.append(mk(OpString, sid, *string_words(nm)))
        ln = first_line.get(fid, 1)
        fn_scope[fid], ins = ext('DebugFunction', sid, fty, src, c(ln), c(0), cu, sid, c(3), c(ln)); global_dbg.append(ins)
for fid, nm in entries:
    tool = new_id(); pre_types.append(mk(OpString, tool, *string_words('naga')))
    args = new_id(); pre_types.append(mk(OpString, args, *string_words('-g')))
    _, ins = ext('DebugEntryPoint', fn_scope[fid], cu, tool, args); global_dbg.append(ins)

# rewrite function bodies
new_body, cur, k = [], None, 0
while k < len(body):
    i = body[k]
    if op(i) == OpFunction:
        cur = i[2]; new_body.append(i); first_block = True; k += 1; continue
    if op(i) == OpLabel:
        new_body.append(i); k += 1
        while k < len(body) and op(body[k]) in (OpVariable, OpPhi, OpLine, OpNoLine):
            if op(body[k]) not in (OpLine, OpNoLine): new_body.append(body[k])
            k += 1
        new_body.append(ext('DebugScope', fn_scope[cur])[1])
        if first_block:
            new_body.append(ext('DebugFunctionDefinition', fn_scope[cur], cur)[1]); first_block = False
        continue
    if op(i) == OpLine:
        new_body.append(ext('DebugLine', src, c(i[2]), c(i[2]), c(i[3]), c(i[3]))[1]); k += 1; continue
    if op(i) == OpNoLine:
        new_body.append(ext('DebugNoLine')[1]); k += 1; continue
    new_body.append(i); k += 1
# OpLine outside functions is legal; leave globals alone

# head: insert extension + import, strings after entry points/execution modes
OpExecutionMode, OpExecutionModeId, OpMemoryModel = 16, 331, 14
# naga emits OpName before OpString/OpSource: the layout wants all strings and sources first
src_ops = (OpString, OpSource, OpSourceContinued, 4)
pre_types = [i for i in head if op(i) in src_ops] + pre_types
head = [i for i in head if op(i) not in src_ops]
# naga-cli leaves out RuntimeDescriptorArray (wgpu's runtime options add it) for binding arrays of buffers
caps = {i[1] for i in head if op(i) == 17}
if any(op(i) == 29 for i in head) and 5302 not in caps:
    head.insert(0, mk(17, 5302))
out = []
ext_done = imp_done = str_done = False
for idx, i in enumerate(head):
    o = op(i)
    if not ext_done and o not in (17, OpExtension):  # after capabilities and extensions
        out.append(mk(OpExtension, *string_words('SPV_KHR_non_semantic_info'))); ext_done = True
    if not imp_done and o not in (17, OpExtension, OpExtInstImport):
        out.append(mk(OpExtInstImport, dbg, *string_words('NonSemantic.Shader.DebugInfo.100'))); imp_done = True
    if not str_done and o not in (17, OpExtension, OpExtInstImport, OpMemoryModel, OpEntryPoint, OpExecutionMode, OpExecutionModeId):
        out.extend(pre_types); str_done = True
    out.append(i)
out.extend(new_types)
out.extend(global_dbg)
out.extend(new_body)

words = header[:3] + [bound, header[4]] + [x for ins in out for x in ins]
open(sys.argv[2], 'wb').write(struct.pack('<%dI' % len(words), *words))
print('functions', len(fn_scope), 'lines', sum(1 for i in body if op(i) == OpLine), 'bound', bound)
