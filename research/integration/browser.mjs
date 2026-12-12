// Optional real-browser smoke test. Node 22+, local Firefox, fresh profile.
// Only fabricated inputs. Camera access denied in the profile and stubbed in-page.
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtempSync, mkdirSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import assert from 'node:assert/strict';

const temp = mkdtempSync(join(tmpdir(), 'dfa-browser-'));
const out = '.runtime/phase5';
mkdirSync(out, {recursive:true});
const firefox = process.env.FIREFOX || ({
    darwin: '/Applications/Firefox.app/Contents/MacOS/firefox',
    win32: join(process.env.ProgramFiles || 'C:\\Program Files', 'Mozilla Firefox', 'firefox.exe')
}[process.platform] || 'firefox');
const python = process.env.PYTHON || (process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const server = spawn(python, ['-B','-u','-c',`
from app import app, result
from outcome import Outcome
from werkzeug.serving import make_server
@app.get('/control')
def control():
    frames = [dict(reason='accepted', score=x, threshold=5.499437332153321, cosine=y, tilt_degrees=t)
              for x, y, t in ((-3.2,.82,2),(1.1,.74,16))]
    return result('Camera login', 'challenge', None, Outcome('accepted',['Fabricated control'],frames),
                  binding='passed', direction='right', gesture='roll')
srv=make_server("127.0.0.1",0,app)
print("PORT",srv.server_port)
srv.serve_forever()
`],{env:{...process.env,DFA_TRIAL_STATION:'0',DFA_ENROLL_DIR:temp,DFA_TRIAL_LOG:join(temp,'unused'),
    DFA_DETECTOR:'community',DFA_CHALLENGE_MODE:'roll',DFA_CROSS_FRAME_IDENTITY:'0'}});
const line = async (stream, pattern) => {
    let output = '';
    for await (const chunk of stream.iterator({destroyOnReturn:false})) {
        output+=chunk;
        const m=output.match(pattern);
        if(m) return m[1];
    }
    throw new Error(output);
};
const timer = setTimeout(()=>{server.kill(); fx?.kill(); process.exitCode=1}, 75000);
let fx, ws;
try {
    server.stderr.pipe(process.stderr);
    const base = 'http://127.0.0.1:'+await line(server.stdout,/PORT (\d+)/);
    writeFileSync(join(temp,'user.js'), 'user_pref("permissions.default.camera", 2);\nuser_pref("permissions.default.microphone", 2);');
    fx=spawn(firefox,['--headless','--no-remote','--profile',temp,'--remote-debugging-port','0','about:blank']);
    const port=await line(fx.stderr,/WebDriver BiDi listening on ws:\/\/[\w.]+:(\d+)/);
    ws=new WebSocket('ws://127.0.0.1:'+port+'/session');
    await once(ws,'open');
    let id=0;
    async function call(method, params) {
        ws.send(JSON.stringify({id:++id,method,params}));
        const [event]=await once(ws,'message');
        const reply=JSON.parse(event.data);
        if(reply.type!=='success') throw new Error(JSON.stringify(reply));
        return reply.result;
    }
    const {capabilities}=await call('session.new',{capabilities:{}});
    console.log(capabilities.browserName,capabilities.browserVersion);
    const {context}=await call('browsingContext.create',{type:'tab'});
    const run=async expression=>{
        const response=await call('script.evaluate',{expression, target:{context},awaitPromise:true});
        if(response.type!=='success') throw new Error(response.exceptionDetails.text);
        return response.result.value;
    };
    const key=async value=>call('input.performActions',{context,actions:[{type:'key',id:'keyboard',
        actions:[{type:'keyDown',value},{type:'keyUp',value}]}]});
    const visit=path=>call('browsingContext.navigate',{context,url:base+path,wait:'complete'});
    const screen=async name=>{
        const {data}=await call('browsingContext.captureScreenshot',{context, origin:'document'});
        writeFileSync(out+'/'+name+'.png',Buffer.from(data,'base64'));
    };
    for(const [width,height] of [[1366,900],[390,844],[320,680]]) {
        await call('browsingContext.setViewport',{context,viewport:{width,height},devicePixelRatio:1});
        for(const [name,path] of [['home','/'],['result','/control'],['camera','/liveness']]) {
            await visit(path);
            assert.equal(await run('innerWidth'), width);
            assert.equal(await run('document.documentElement.scrollWidth'),width);
            assert.ok(await run('document.querySelector("h1").textContent.trim()'));
            await screen(name+width);
            const focused=[];
            for(let i=0;i<3;i++){
                await key('\uE004');
                focused.push(await run('document.activeElement.id||document.activeElement.tagName'));
                assert.ok(await run('getComputedStyle(document.activeElement).outlineStyle!=="none"'));
            }
            console.log(name,width,focused);
            if(name==='home'){
                assert.equal(await run('document.querySelector(".scan").naturalWidth > 0'),true);
                assert.equal(await run('document.querySelector("form").checkValidity()'),false);
                assert.ok(await run("document.getElementById('enroll-submit').disabled"));
            }
            if(name==='result') assert.ok(await run('document.querySelector(".checks").textContent.includes("+14.0000")'));
        }
    }
    // Resolve a fabricated permission request only after Escape. No access to a media device.
    await run(`Object.defineProperty(navigator,"mediaDevices",{value:{getUserMedia:()=>new Promise(r=>window.respond=r)}});
        document.querySelector('#name').value='control'; document.querySelector('#trial').value='genuine';
        document.querySelector('#step').click();true`);
    assert.equal(await run('document.querySelector("#cancel").hidden'),false);
    await key('\uE00C');
    assert.equal(await run('document.querySelector("#trial").value'),"");
    assert.ok(await run(`window.respond({getTracks:()=>[{stop:()=>window.stopped=true}]});
        new Promise(r=>setTimeout(()=>r(window.stopped && document.activeElement.id==='step' && document.querySelector("#cancel").hidden),50))`));
    const times=await run(`(async()=>{
        const canvas=document.createElement('canvas'); canvas.width=1920;canvas.height=1080;
        const ctx=canvas.getContext('2d'), gradient=ctx.createLinearGradient(0,0,1920,1080);
        gradient.addColorStop(0,'#112233'); gradient.addColorStop(1,'#fedcba'); ctx.fillStyle=gradient;
        const ms=[];
        for(let i=0;i<13;i++){
            ctx.fillRect(0,0,1920,1080);
            const start=performance.now();
            await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
            if(i)ms.push(performance.now()-start);
        }
        return JSON.stringify(ms);
    })()`);
    console.log("Fabricated gradient 1080p PNG ms", times);

    // Build one enrollment across multiple selections and a synthetic camera capture.
    await visit('/');
    const waitFor = async condition => {
        for (let i=0; i<100; i++) {
            if (await run(condition)) return;
            await delay(50);
        }
        throw new Error('Enrollment timed out waiting for ' + condition);
    };
    await run(`
        window.lookup = id => document.getElementById(id);
        lookup('enroll-name').value = 'sample';
        window.surface = document.createElement('canvas');
        surface.width = 320;
        surface.height = 240;
        window.paint = color => {
            const ctx = surface.getContext('2d');
            ctx.fillStyle = color;
            ctx.fillRect(0, 0, surface.width, surface.height);
        };
        window.choose = async color => {
            paint(color);
            const file = new File([await new Promise(r => surface.toBlob(r))], color+'.png', {type:'image/png'});
            const transfer = new DataTransfer();
            transfer.items.add(file);
            const picker = lookup('choose-photos');
            picker.files = transfer.files;
            picker.dispatchEvent(new Event('change', {bubbles:true}));
        };
        Object.defineProperty(navigator, 'mediaDevices', {value:{getUserMedia:async options=>{
            if (options.audio !== false) throw new Error('Unexpected audio');
            const stream = surface.captureStream(20);
            window.enrollTrack = stream.getVideoTracks()[0];
            let n = 0;
            const timer = setInterval(() => {
                if (!stream.active) return clearInterval(timer);
                paint('hsl('+((++n*23)%360)+'deg 90% 40%)');
            }, 45);
            return stream;
        }}});
        choose('red')`);
    await waitFor("lookup('photos').files.length === 1");
    await run("choose('blue')");
    await waitFor("lookup('photos').files.length === 2");
    assert.ok(await run("lookup('enroll-submit').disabled || !lookup('photos').form.checkValidity()"));
    await run("lookup('photo-list').querySelector('button').click()");
    await waitFor("lookup('photos').files.length === 1");
    assert.equal(await run("lookup('photos').files[0].name"), 'blue.png');
    await run("choose('green')");
    await waitFor("lookup('photos').files.length === 2");
    const start = async () => {
        await run("lookup('enroll-start').click()");
        await waitFor("lookup('enroll-capture').getClientRects().length > 0 && !lookup('enroll-capture').disabled");
    };
    await start();
    await waitFor("lookup('pose-cue').textContent === 'Fit your face inside the outline'");
    assert.ok(await run(`!lookup('pose-overlay').hidden &&
        document.querySelector('#pose-map').getBoundingClientRect().width > 0 &&
        lookup('pose-eyes').getAttribute('visibility') === 'hidden'`));
    await run("lookup('pose-enabled').click()");
    assert.ok(await run("lookup('pose-overlay').hidden && lookup('pose-readout').hidden"));
    await run("lookup('pose-enabled').click()");
    await run("lookup('enroll-stop').click()");
    await waitFor("enrollTrack.readyState === 'ended'");
    assert.ok(await run("lookup('pose-overlay').hidden"));
    assert.equal(await run("lookup('photos').files.length"), 2);
    await start();
    await run("lookup('enroll-capture').click()");
    await waitFor("lookup('photos').files.length === 3 && !lookup('enroll-submit').disabled && enrollTrack.readyState === 'ended'");
    assert.equal(await run("new FormData(lookup('photos').form).getAll('photos').length"), 3);
    assert.ok(await run(`
        lookup('enroll').addEventListener('submit', e => e.preventDefault());
        lookup('enroll-submit').click();
        lookup('enroll-submit').disabled`));
    await run("window.dispatchEvent(new Event('pagehide'))");
    assert.ok(await run("enrollTrack.readyState === 'ended' && lookup('photos').files.length === 0 && !lookup('enroll-name').value"));
    console.log('Enrollment minimum, multi-select, removal, camera stop, capture and cleanup passed');
    await call('session.end',{});
} finally {
    clearTimeout(timer); ws?.close();
    for(const p of [fx,server]) if(p && p.exitCode===null && !p.signalCode) {
        const done=once(p,'exit'); p.kill(); await done;
    }
    rmSync(temp,{recursive:true,force:true});
}
