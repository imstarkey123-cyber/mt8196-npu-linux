# SPDX-License-Identifier: GPL-2.0
"""tfl.py — minimal TFLite flatbuffer builder (enough for a transformer decode graph).

g = Graph()
x = g.input("x", [1, 2560])                      # float32 activation
w = g.const_q("w", wq, scales, bits=4)           # per-channel symmetric weights (int4/int8)
y = g.fc(x, w)                                   # hybrid FC (float act, quantized weights)
g.output(y); open("m.tflite","wb").write(g.serialize())
"""
import flatbuffers
import numpy as np
import tflite as T

TT = T.TensorType
BO = T.BuiltinOperator
NP2TT = {np.dtype(np.float32): TT.FLOAT32, np.dtype(np.int32): TT.INT32, np.dtype(np.int8): TT.INT8,
         np.dtype(np.int16): TT.INT16, np.dtype(np.int64): TT.INT64, np.dtype(np.float16): TT.FLOAT16}


def pack4(w):
    flat = (w.reshape(-1).astype(np.int8) & 0x0F).astype(np.uint8)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.uint8)])
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


class Graph:
    def __init__(self):
        self.buffers = [b""]
        self.tensors = []      # dict(name, shape, type, buf, quant)
        self.ops = []          # (opcode, inputs, outputs, opt_type, opt_builder_fn)
        self.opcodes = {}      # (builtin, version) -> index
        self.inputs, self.outputs = [], []
        self.shapes = {}

    # ---- tensors ---------------------------------------------------------
    def _tensor(self, name, shape, ttype, data=None, quant=None):
        buf = 0
        if data is not None:
            self.buffers.append(data)
            buf = len(self.buffers) - 1
        self.tensors.append(dict(name=name, shape=list(map(int, shape)), type=ttype, buf=buf, quant=quant))
        return len(self.tensors) - 1

    def shape(self, t):
        return self.tensors[t]["shape"]

    def input(self, name, shape, dtype=np.float32):
        t = self._tensor(name, shape, NP2TT[np.dtype(dtype)])
        self.inputs.append(t)
        return t

    def output(self, t):
        self.outputs.append(t)

    def act(self, name, shape, ttype=TT.FLOAT32):
        return self._tensor(name, shape, ttype)

    def const(self, name, arr):
        arr = np.ascontiguousarray(arr)
        return self._tensor(name, arr.shape, NP2TT[arr.dtype], arr.tobytes())

    def const_q(self, name, q, scales, bits=8, qdim=0):
        """symmetric per-channel quantized constant; q = int8 array holding values in range"""
        data = q.astype(np.int8).tobytes() if bits == 8 else pack4(q)
        quant = dict(scale=np.asarray(scales, np.float32).reshape(-1),
                     zp=np.zeros(np.size(scales), np.int64), qdim=qdim)
        return self._tensor(name, q.shape, TT.INT8 if bits == 8 else TT.INT4, data, quant)

    # ---- ops -------------------------------------------------------------
    def _op(self, builtin, ins, outs, opt_type=0, opt=None, version=1):
        key = (builtin, version)
        if key not in self.opcodes:
            self.opcodes[key] = len(self.opcodes)
        self.ops.append((self.opcodes[key], list(ins), list(outs), opt_type, opt))
        return outs[0] if len(outs) == 1 else outs

    def _new(self, ref_shape, name=None):
        return self.act(name or f"t{len(self.tensors)}", ref_shape)

    def fc(self, x, w, bias=None, name=None):
        n = self.shape(w)[0]
        out = self._new(self.shape(x)[:-1] + [n], name)

        def opt(b):
            T.FullyConnectedOptionsStart(b)
            T.FullyConnectedOptionsAddFusedActivationFunction(b, 0)
            T.FullyConnectedOptionsAddKeepNumDims(b, True)
            T.FullyConnectedOptionsAddAsymmetricQuantizeInputs(b, False)
            return T.FullyConnectedOptionsEnd(b)
        ins = [x, w, bias if bias is not None else -1]
        wt = self.tensors[w]["type"]
        ver = 1 if wt == TT.FLOAT32 else (13 if wt == TT.INT4 else 9)
        return self._op(BO.FULLY_CONNECTED, ins, [out], T.BuiltinOptions.FullyConnectedOptions, opt, ver)

    def _binary(self, builtin, opts_mod, a, b_, name=None):
        sa, sb = self.shape(a), self.shape(b_)
        n = max(len(sa), len(sb))
        sa2, sb2 = [1] * (n - len(sa)) + sa, [1] * (n - len(sb)) + sb
        out = self._new([max(p, q) for p, q in zip(sa2, sb2)], name)
        start, add, end, otype = opts_mod

        def opt(b):
            start(b); add(b, 0); return end(b)
        return self._op(builtin, [a, b_], [out], otype, opt, 1)

    def add(self, a, b, name=None):
        return self._binary(BO.ADD, (T.AddOptionsStart, T.AddOptionsAddFusedActivationFunction,
                                     T.AddOptionsEnd, T.BuiltinOptions.AddOptions), a, b, name)

    def mul(self, a, b, name=None):
        return self._binary(BO.MUL, (T.MulOptionsStart, T.MulOptionsAddFusedActivationFunction,
                                     T.MulOptionsEnd, T.BuiltinOptions.MulOptions), a, b, name)

    def logistic(self, x, name=None):
        return self._op(BO.LOGISTIC, [x], [self._new(self.shape(x), name)])

    def rsqrt(self, x, name=None):
        return self._op(BO.RSQRT, [x], [self._new(self.shape(x), name)])

    def mean(self, x, axis, name=None):
        s = list(self.shape(x)); s[axis] = 1
        ax = self.const(f"ax{len(self.tensors)}", np.array([axis], np.int32))

        def opt(b):
            T.ReducerOptionsStart(b); T.ReducerOptionsAddKeepDims(b, True); return T.ReducerOptionsEnd(b)
        return self._op(BO.MEAN, [x, ax], [self._new(s, name)], T.BuiltinOptions.ReducerOptions, opt)

    def reshape(self, x, shape, name=None):
        sh = self.const(f"sh{len(self.tensors)}", np.array(shape, np.int32))

        def opt(b):
            T.ReshapeOptionsStart(b); return T.ReshapeOptionsEnd(b)
        return self._op(BO.RESHAPE, [x, sh], [self._new(shape, name)], T.BuiltinOptions.ReshapeOptions, opt)

    def transpose(self, x, perm, name=None):
        p = self.const(f"perm{len(self.tensors)}", np.array(perm, np.int32))
        s = [self.shape(x)[i] for i in perm]

        def opt(b):
            T.TransposeOptionsStart(b); return T.TransposeOptionsEnd(b)
        return self._op(BO.TRANSPOSE, [x, p], [self._new(s, name)], T.BuiltinOptions.TransposeOptions, opt)

    def concat(self, xs, axis, name=None):
        s = list(self.shape(xs[0])); s[axis] = sum(self.shape(x)[axis] for x in xs)

        def opt(b):
            T.ConcatenationOptionsStart(b); T.ConcatenationOptionsAddAxis(b, axis)
            T.ConcatenationOptionsAddFusedActivationFunction(b, 0); return T.ConcatenationOptionsEnd(b)
        return self._op(BO.CONCATENATION, xs, [self._new(s, name)], T.BuiltinOptions.ConcatenationOptions, opt)

    def bmm(self, a, b_, adj_y=False, name=None):
        sa, sb = self.shape(a), self.shape(b_)
        n = sb[-2] if adj_y else sb[-1]
        out = self._new(sa[:-1] + [n], name)

        def opt(b):
            T.BatchMatMulOptionsStart(b); T.BatchMatMulOptionsAddAdjX(b, False)
            T.BatchMatMulOptionsAddAdjY(b, adj_y); return T.BatchMatMulOptionsEnd(b)
        return self._op(BO.BATCH_MATMUL, [a, b_], [out], T.BuiltinOptions.BatchMatMulOptions, opt)

    def slice(self, x, begin, size, name=None):
        bg = self.const(f"sb{len(self.tensors)}", np.array(begin, np.int32))
        sz = self.const(f"ss{len(self.tensors)}", np.array(size, np.int32))

        def opt(b):
            T.SliceOptionsStart(b); return T.SliceOptionsEnd(b)
        return self._op(BO.SLICE, [x, bg, sz], [self._new(list(size), name)], T.BuiltinOptions.SliceOptions, opt)

    def softmax(self, x, name=None):
        def opt(b):
            T.SoftmaxOptionsStart(b); T.SoftmaxOptionsAddBeta(b, 1.0); return T.SoftmaxOptionsEnd(b)
        return self._op(BO.SOFTMAX, [x], [self._new(self.shape(x), name)], T.BuiltinOptions.SoftmaxOptions, opt)


    # ---- int16-activation path (16a4w) ------------------------------------
    def quantize(self, x, scale, name=None):
        """float -> int16 symmetric (zero point 0)"""
        out = self._tensor(name or f"q{len(self.tensors)}", self.shape(x), TT.INT16,
                           quant=dict(scale=np.array([scale], np.float32), zp=np.zeros(1, np.int64), qdim=0))
        return self._op(BO.QUANTIZE, [x], [out])

    def dequantize(self, x, name=None):
        return self._op(BO.DEQUANTIZE, [x], [self._new(self.shape(x), name)], version=1)

    def fc_q(self, xq, w, out_scale, name=None):
        """int16 activation x int4/int8 per-channel weights -> int16 output (scale out_scale)"""
        n = self.shape(w)[0]
        s_in = float(self.tensors[xq]["quant"]["scale"][0])
        ws = self.tensors[w]["quant"]["scale"]
        bsc = (s_in * ws).astype(np.float32)
        bias = self._tensor(f"bias{len(self.tensors)}", [n], TT.INT32, np.zeros(n, np.int32).tobytes(),
                            dict(scale=bsc, zp=np.zeros(n, np.int64), qdim=0))
        out = self._tensor(name or f"y{len(self.tensors)}", self.shape(xq)[:-1] + [n], TT.INT16,
                           quant=dict(scale=np.array([out_scale], np.float32), zp=np.zeros(1, np.int64), qdim=0))

        def opt(b):
            T.FullyConnectedOptionsStart(b)
            T.FullyConnectedOptionsAddFusedActivationFunction(b, 0)
            T.FullyConnectedOptionsAddKeepNumDims(b, True)
            return T.FullyConnectedOptionsEnd(b)
        wt = self.tensors[w]["type"]
        return self._op(BO.FULLY_CONNECTED, [xq, w, bias], [out], T.BuiltinOptions.FullyConnectedOptions, opt,
                        7 if wt == TT.INT8 else 10)

    def qfc(self, x, w, s_in, s_out, name=None):
        """float x -> quantize -> fc_q -> dequantize -> float"""
        return self.dequantize(self.fc_q(self.quantize(x, s_in), w, s_out), name)

    # ---- serialize -------------------------------------------------------
    def serialize(self, desc="navi-npu"):
        b = flatbuffers.Builder(1 << 24)

        def vec(vals, kind):
            vals = list(vals)
            size = {"i32": 4, "f32": 4, "i64": 8, "off": 4}[kind]
            b.StartVector(size, len(vals), size)
            for v in reversed(vals):
                {"i32": lambda v: b.PrependInt32(int(v)), "f32": lambda v: b.PrependFloat32(float(v)),
                 "i64": lambda v: b.PrependInt64(int(v)), "off": b.PrependUOffsetTRelative}[kind](v)
            return b.EndVector()

        bufs = []
        for d in self.buffers:
            dv = b.CreateByteVector(d) if d else None
            T.BufferStart(b)
            if dv is not None:
                T.BufferAddData(b, dv)
            bufs.append(T.BufferEnd(b))
        tens = []
        for t in self.tensors:
            nm = b.CreateString(t["name"]); sv = vec(t["shape"], "i32"); q = None
            if t["quant"] is not None:
                sc = vec(t["quant"]["scale"], "f32"); zp = vec(t["quant"]["zp"], "i64")
                T.QuantizationParametersStart(b); T.QuantizationParametersAddScale(b, sc)
                T.QuantizationParametersAddZeroPoint(b, zp)
                T.QuantizationParametersAddQuantizedDimension(b, t["quant"]["qdim"])
                q = T.QuantizationParametersEnd(b)
            T.TensorStart(b); T.TensorAddShape(b, sv); T.TensorAddType(b, t["type"])
            T.TensorAddBuffer(b, t["buf"]); T.TensorAddName(b, nm)
            if q is not None:
                T.TensorAddQuantization(b, q)
            tens.append(T.TensorEnd(b))
        ops = []
        for opc, ins, outs, otype, optfn in self.ops:
            o = optfn(b) if optfn else None
            iv = vec(ins, "i32"); ov = vec(outs, "i32")
            T.OperatorStart(b); T.OperatorAddOpcodeIndex(b, opc); T.OperatorAddInputs(b, iv)
            T.OperatorAddOutputs(b, ov)
            if o is not None:
                T.OperatorAddBuiltinOptionsType(b, otype); T.OperatorAddBuiltinOptions(b, o)
            ops.append(T.OperatorEnd(b))
        tv = vec(tens, "off"); ov = vec(ops, "off")
        inv = vec(self.inputs, "i32"); outv = vec(self.outputs, "i32"); nm = b.CreateString("main")
        T.SubGraphStart(b); T.SubGraphAddTensors(b, tv); T.SubGraphAddOperators(b, ov)
        T.SubGraphAddInputs(b, inv); T.SubGraphAddOutputs(b, outv); T.SubGraphAddName(b, nm)
        sg = T.SubGraphEnd(b)
        ocs = []
        for (bi, ver), _ in sorted(self.opcodes.items(), key=lambda kv: kv[1]):
            T.OperatorCodeStart(b)
            T.OperatorCodeAddDeprecatedBuiltinCode(b, min(bi, 127))
            T.OperatorCodeAddBuiltinCode(b, bi); T.OperatorCodeAddVersion(b, ver)
            ocs.append(T.OperatorCodeEnd(b))
        sgv = vec([sg], "off"); ocv = vec(ocs, "off"); bv = vec(bufs, "off"); d = b.CreateString(desc)
        T.ModelStart(b); T.ModelAddVersion(b, 3); T.ModelAddOperatorCodes(b, ocv)
        T.ModelAddSubgraphs(b, sgv); T.ModelAddDescription(b, d); T.ModelAddBuffers(b, bv)
        m = T.ModelEnd(b)
        b.Finish(m, file_identifier=b"TFL3")
        return bytes(b.Output())
