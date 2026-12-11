"""Minimal class-file rewriting for packaging (mc/universal.py): no dependencies, no bytecode changes.

Supports renaming strings in the constant pool (class references, descriptors, signatures), making package-private
classes and members public, and dropping local-variable debug tables. Everything else is copied byte for byte.
"""
import struct

# Constant-pool entry sizes after the tag byte (CONSTANT_Utf8 is variable).
_CP_SIZES = {3: 4, 4: 4, 5: 8, 6: 8, 7: 2, 8: 2, 9: 4, 10: 4, 11: 4, 12: 4, 15: 3, 16: 2, 17: 4, 18: 4, 19: 2, 20: 2}
ACC_PUBLIC, ACC_PRIVATE, ACC_PROTECTED = 0x0001, 0x0002, 0x0004
DEBUG_LOCALS = frozenset({b'LocalVariableTable', b'LocalVariableTypeTable'})


class ClassFile:
    def __init__(self, data):
        self.data = data
        self.utf8 = {}  # index -> bytes
        count = struct.unpack('>H', data[8:10])[0]
        pos, i = 10, 1
        self.cp_entries = []  # (index, tag, raw bytes incl. tag)
        while i < count:
            tag = data[pos]
            if tag == 1:
                n = struct.unpack('>H', data[pos + 1:pos + 3])[0]
                self.utf8[i] = data[pos + 3:pos + 3 + n]
                self.cp_entries.append((i, tag, None))
                pos += 3 + n
            else:
                size = 1 + _CP_SIZES[tag]
                self.cp_entries.append((i, tag, data[pos:pos + size]))
                pos += size
            i += 2 if tag in (5, 6) else 1
        self.cp_count = count
        self.body = pos  # access_flags onwards

    def strings(self):
        """The constant pool's Utf8 strings (class names, descriptors, signatures, string literals, ...)."""
        return list(self.utf8.values())

    def write(self, rename=None, publicize=False, drop_code_attrs=frozenset()):
        """
        rename: function(bytes) -> bytes applied to every Utf8 constant.
        publicize: package-private (no access modifier) class, fields, methods and inner-class entries become public.
        drop_code_attrs: names of Code sub-attributes to remove (e.g. DEBUG_LOCALS).
        """
        utf8 = {i: (rename(s) if rename else s) for i, s in self.utf8.items()}
        out = bytearray(self.data[:8]) + struct.pack('>H', self.cp_count)
        for i, tag, raw in self.cp_entries:
            if tag == 1:
                s = utf8[i]
                out += b'\x01' + struct.pack('>H', len(s)) + s
            else:
                out += raw
        d, pos = self.data, self.body
        flags = struct.unpack('>H', d[pos:pos + 2])[0]
        if publicize:
            flags |= ACC_PUBLIC  # top-level classes are public or package-private
        out += struct.pack('>H', flags) + d[pos + 2:pos + 6]
        pos += 6
        n = struct.unpack('>H', d[pos:pos + 2])[0]
        out += d[pos:pos + 2 + 2 * n]
        pos += 2 + 2 * n
        for _ in range(2):  # fields, methods
            n = struct.unpack('>H', d[pos:pos + 2])[0]
            out += d[pos:pos + 2]
            pos += 2
            for _ in range(n):
                f = struct.unpack('>H', d[pos:pos + 2])[0]
                if publicize and not f & (ACC_PUBLIC | ACC_PRIVATE | ACC_PROTECTED):
                    f |= ACC_PUBLIC
                out += struct.pack('>H', f) + d[pos + 2:pos + 6]
                pos += 6
                pos, attrs = self._attributes(pos, publicize, drop_code_attrs)
                out += attrs
        pos, attrs = self._attributes(pos, publicize, drop_code_attrs)
        out += attrs
        return bytes(out)

    def _attributes(self, pos, publicize, drop_code_attrs):
        d = self.data
        n = struct.unpack('>H', d[pos:pos + 2])[0]
        pos += 2
        out = bytearray(struct.pack('>H', n))
        for _ in range(n):
            name_i, length = struct.unpack('>HI', d[pos:pos + 6])
            body = d[pos + 6:pos + 6 + length]
            pos += 6 + length
            name = self.utf8.get(name_i, b'')
            if name == b'Code' and drop_code_attrs:
                body = self._code(body, drop_code_attrs)
            elif name == b'InnerClasses' and publicize:
                body = self._inner_classes(body)
            out += struct.pack('>HI', name_i, len(body)) + body
        return pos, bytes(out)

    def _code(self, body, drop):
        code_len = struct.unpack('>I', body[4:8])[0]
        p = 8 + code_len
        p += 2 + 8 * struct.unpack('>H', body[p:p + 2])[0]  # exception table
        n = struct.unpack('>H', body[p:p + 2])[0]
        q, kept = p + 2, []
        for _ in range(n):
            name_i, length = struct.unpack('>HI', body[q:q + 6])
            if self.utf8.get(name_i, b'') not in drop:
                kept.append(body[q:q + 6 + length])
            q += 6 + length
        return body[:p] + struct.pack('>H', len(kept)) + b''.join(kept)

    @staticmethod
    def _inner_classes(body):
        n = struct.unpack('>H', body[:2])[0]
        out = bytearray(body[:2])
        for k in range(n):
            entry = body[2 + 8 * k:10 + 8 * k]
            f = struct.unpack('>H', entry[6:8])[0]
            if not f & (ACC_PUBLIC | ACC_PRIVATE | ACC_PROTECTED):
                f |= ACC_PUBLIC
            out += entry[:6] + struct.pack('>H', f)
        return bytes(out)
