#!/usr/bin/env python3
"""CPU-only checks of OWNER's cache parser, slot guard, and experiment readout."""
import contextlib, io, json, runpy, tempfile, unittest
from pathlib import Path
W=Path(__file__).resolve().parents[2]
build=runpy.run_path(str(W/'tools/hip/owner_build.py'))
window=runpy.run_path(str(W/'tools/hip/owner_window.py'))

class Harness(unittest.TestCase):
    def test_slot_guard(self):
        fn=build['slot'];old=fn.__globals__['H']
        try:
            fn.__globals__['H']=Path(tempfile.mkdtemp(prefix='slot-closed-',dir=W/'scratch'))
            with self.assertRaisesRegex(RuntimeError,'refused outside'):fn()
        finally:fn.__globals__['H']=old

    def test_test_output_archive(self):
        root=Path(tempfile.mkdtemp(prefix='owner-archive-',dir=W/'scratch'))
        out=root/'owner-tests';out.mkdir()
        (out/'failed.out').write_bytes(bytes([0,255])+b'failed run evidence')
        archive=build['archive_test_output'](out,root/'trash')
        self.assertFalse(out.exists())
        self.assertEqual((archive/'failed.out').read_bytes(),bytes([0,255])+b'failed run evidence')
        out.mkdir()
        (out/'next.out').write_text('another failed run')
        other=build['archive_test_output'](out,root/'trash')
        self.assertNotEqual(archive,other)
        self.assertTrue((archive/'failed.out').is_file())
        self.assertIsNone(build['archive_test_output'](out,root/'trash'))

    def test_cache_parser(self):
        p=Path(tempfile.mkdtemp(prefix='cache-parser-',dir=W/'scratch'))/'CMakeCache.txt'
        p.write_text('STRATA_EXAMPLE:BOOL=ON\nCMAKE_HIP_FLAGS:STRING=-O3 -g\nGPU_TARGETS:STRING=gfx1030;gfx1036\nCMAKE_HOME_DIRECTORY:INTERNAL=not-replayed\n')
        self.assertEqual(build['options'](p),{'STRATA_EXAMPLE':('BOOL','ON'),'CMAKE_HIP_FLAGS':('STRING','-O3 -g'),'GPU_TARGETS':('STRING','gfx1030;gfx1036')})

    def test_arms(self):
        arms=window['ARMS'];self.assertEqual(len(arms),16)
        self.assertEqual(arms['all'][1],{f:'1' for f in window['FLAGS']})
        self.assertEqual(build['VARIANTS']['head'],{'STRATA_RDNA2_DOT_Z_HEAD':'ON','STRATA_RDNA2_DOT_Z_MODE':'2'})

    def fixture(self):
        root=Path(tempfile.mkdtemp(prefix='owner-readout-',dir=W/'scratch'))
        arms=['m','o','kq8','all']
        (root/'cases.json').write_text(json.dumps({k:['case'] for k in ('read36','read120','agent','edit')}))
        for kind in ('read36','read120','agent','edit'):
            for a in arms:
                for pa in (1,2):
                    d=root/f'{a}_{kind}_{pa}';d.mkdir()
                    j={'choices':[{'message':{'content':'synthetic test text'}}],
                       'timings':{'predicted_n':120,'predicted_per_second':60.,'prompt_n':36000,'prompt_ms':1000.}}
                    (d/'out_case.json').write_text(json.dumps(j))
                    log='100% of the experts resident\n'+'zero-doorbell graph\n'*4
                    if a in ('kq8','all'):log+='strata owner: STRATA_QSA_KQ8=1 device=0\n'
                    (d/'engine.log').write_text(log)
                    trace=['# request 0']
                    for i in range(30):
                        T=i%3+1;t=i*30
                        trace += [f'{t} L0 {i} {T} 0',f'{t+8} F0 {i}',f'{t+8} L1 {i} {T} 0',f'{t+16} F1 {i}',f'{t+16} V {i} 1 1']
                    (d/'pipeline.trace').write_text('\n'.join(trace)+'\n')
        return root,arms

    def read(self,root,arms):
        with contextlib.redirect_stdout(io.StringIO()):return window['summarize'](root,arms,[])

    def test_readout_gates(self):
        root,arms=self.fixture()
        self.assertEqual(self.read(root,arms),0)
        results=json.loads((root/'results.json').read_text())
        self.assertEqual(results['rows']['o_agent_1']['stage_medians_ms']['s0_T1'],8.)
        p=root/'kq8_agent_2/out_case.json';j=json.loads(p.read_text());j['choices'][0]['message']['content']='changed approximate';p.write_text(json.dumps(j))
        self.assertEqual(self.read(root,arms),0) # numerical experiments report differences, never claim exactness
        p=root/'o_agent_2/out_case.json';j=json.loads(p.read_text());j['choices'][0]['message']['content']='changed exact';p.write_text(json.dumps(j))
        self.assertEqual(self.read(root,arms),1)
        (root/'all_edit_1/engine.log').write_text('missing engagement and residency')
        self.assertEqual(self.read(root,arms),1)
        failures=json.loads((root/'results.json').read_text())['failures']
        self.assertTrue(any('never engaged' in x for x in failures))
        self.assertTrue(any('not proven fully resident' in x for x in failures))

if __name__=='__main__':unittest.main()
