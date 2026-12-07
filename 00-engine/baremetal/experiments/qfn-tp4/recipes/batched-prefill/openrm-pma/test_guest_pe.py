import unittest

from guest_pe import pe_include, relative_pointers


def report(*entries):
    return (f"Relocation section '.rela.dyn' at offset 0x700 contains {len(entries)} entries:\n"
            "Offset  Info  Type  Symbol's Value  Symbol's Name + Addend\n"
            + "\n".join(entries))


class GuestPE(unittest.TestCase):
    def test_reject_invalid_pointer(self):
        for invalid in ("1ff8 8 R_X86_64_RELATIVE 1",     # slot outside writable data
                        "2001 8 R_X86_64_RELATIVE 1",     # unaligned field
                        "2030 8 R_X86_64_RELATIVE 1",     # past end of data
                        "2000 8 R_X86_64_RELATIVE 1000",  # target in the padding
                        "2000 8 R_X86_64_RELATIVE 2030",  # target after last byte
                        "2000 1 R_X86_64_64 1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                relative_pointers(report(invalid),64,0x2000,48)
        row = "2000 8 R_X86_64_RELATIVE 10"
        with self.assertRaises(ValueError):
            relative_pointers(report(row,row),64,0x2000,48)

    def test_pe_pages_and_padding(self):
        entries = report("3000 8 R_X86_64_RELATIVE 2000","2000 8 R_X86_64_RELATIVE 3f")
        pairs = relative_pointers(entries,64,0x2000,0x1008)
        self.assertEqual(pairs,[(0x2000,0x3f),(0x3000,0x2000)])
        source = pe_include(pairs,0x2000,0x1008)
        self.assertIn("dd data_page+0,12\n    dw 0xa000,0xa040",source)
        self.assertIn("dd data_page+4096,12\n    dw 0xa040,0x0",source)
        self.assertIn('incbin "build/pma-data.bin",8,4088',source)
        self.assertEqual(source.count("dq PREFERRED_BASE+pma_text+"),2)

    def test_pointer_free_module(self):
        self.assertEqual(relative_pointers("There are no relocations in this file.",64,0x2000,8),[])
        self.assertIn('incbin "build/pma-data.bin",0,8',pe_include([],0x2000,8))


if __name__ == "__main__":
    unittest.main()
