// Synthetic browser checks only. Start the opt-in station separately. Node 22+ and Firefox.
// A disposable profile denies all camera and microphone requests. Only a canvas supplies frames.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const port = Number(process.argv[2] ?? 5088);
assert.ok(Number.isInteger(port) && port > 0 && port <= 65535, 'Expected a local station port');
const url = 'http://127.0.0.1:' + port + '/observer';
const firefox = process.env.FIREFOX || ({
    darwin: '/Applications/Firefox.app/Contents/MacOS/firefox',
    win32: join(process.env.ProgramFiles || 'C:\\Program Files', 'Mozilla Firefox', 'firefox.exe')
}[process.platform] || 'firefox');
const profile = mkdtempSync(join(tmpdir(), 'dfa-preview-'));
writeFileSync(join(profile, 'user.js'), ['camera','microphone']
    .map(key => `user_pref("permissions.default.${key}", 2);`).join('\n'));
const fx = spawn(firefox, ['--headless','--no-remote','--profile',profile,'--remote-debugging-port','0','about:blank']);
const timer = setTimeout(() => fx.kill(), 50000);
let socket;
try {
    let output = '';
    for await (const chunk of fx.stderr.iterator({destroyOnReturn:false})) {
        output += chunk;
        const port = output.match(/WebDriver BiDi listening on ws:\/\/[\w.]+:(\d+)/)?.[1];
        if (port) {
            socket = new WebSocket('ws://127.0.0.1:'+port+'/session');
            break;
        }
    }
    assert.ok(socket, output);
    await once(socket, 'open');
    let id = 0;
    async function call(method,params) {
        socket.send(JSON.stringify({id:++id,method,params}));
        const [event] = await once(socket, 'message');
        const msg = JSON.parse(event.data);
        assert.equal(msg.type, 'success', msg.message);
        return msg.result;
    }
    const {capabilities} = await call('session.new',{capabilities:{}});
    console.log('Synthetic preview on',capabilities.browserName,capabilities.browserVersion);
    const {context} = await call('browsingContext.create',{type:'tab'});
    const view = (width,height) => call('browsingContext.setViewport',{context,viewport:{width,height},devicePixelRatio:1});
    const key = value => call('input.performActions',{context,actions:[{type:'key',id:'keyboard',
        actions:[{type:'keyDown',value},{type:'keyUp',value}]}]});
    async function run(expression) {
        const response = await call('script.evaluate',{expression,target:{context},awaitPromise:true});
        if (response.type!=='success') throw Error(response.exceptionDetails.text);
        return response.result.value;
    }
    async function wait(condition) {
        for (let i=0;i<100;i++) {
            if (await run(`Boolean(${condition})`)) return;
            await sleep(70);
        }
        throw Error(condition+' timed out. '+await run('el("status").innerText'));
    }
    async function activate(name) {
        await wait(`!el("${name}").disabled && el("${name}").getClientRects().length`);
        await run(`el("${name}").focus()`);
        assert.equal(await run('document.activeElement.id'), name);
        await key('\uE007'); // Enter
    }
    const fit = async () => {
        for (const [w,h] of [[320,680],[1366,768],[1280,720]]) {
            await view(w,h);
            assert.equal(await run('document.documentElement.scrollWidth'), w);
        }
    };
    async function screenshot(name) {
        if (!process.argv.includes('--layout')) return;
        const {data} = await call('browsingContext.captureScreenshot', {context, origin:'document'});
        mkdirSync('.runtime/phase8', {recursive:true, mode:0o700});
        writeFileSync('.runtime/phase8/'+name+'.png', Buffer.from(data,'base64'), {mode:0o600});
    }

    await view(1280,720);
    await call('browsingContext.navigate',{context,url,wait:'complete'});
    assert.match(await run('document.body.innerText'),/Research preview · does not decide login/i);
    // Replace in this page only. No permission is granted even if injection fails.
    await run(`
        window.el=id=>document.getElementById(id);
        window.kind='deny';
        window.uses=0;
        window.camera=()=>{
            let c=document.createElement("canvas"), n=0;
            c.width=640; c.height=360;
            let stream=c.captureStream(20), ctx=c.getContext("2d");
            let draw=setInterval(()=>{
                if (!stream.active) return clearInterval(draw);
                ctx.fillStyle='hsl('+((++n*11)%360)+'deg 90% 42%)';
                ctx.fillRect(0,0,640,360);
            },40);
            window.track=stream.getTracks()[0];
            return stream;
        };
        Object.defineProperty(navigator,'mediaDevices',{value:{getUserMedia:async options=>{
            uses++;
            if (options.audio!==false) throw Error("Unexpected audio");
            if (kind==='deny') throw new DOMException("denied","NotAllowedError");
            if (kind==='late') return new Promise(r=>window.resolveStream=r);
            return camera();
        }}});
        const send=window.fetch.bind(window);
        window.sent=0;
        window.fetch=async (path,options)=>{
            if (!String(path).endsWith('/observer/replay')) return send(path,options);
            const body=JSON.parse(options.body);
            window.sent++;
            window.uploadOK=body.refs.length===3 && new Set(body.refs).size===3 &&
                body.refs.every(x=>x.startsWith('data:image/jpeg;base64,')) &&
                body.slots.length>0 && body.slots.length<=26 && options.body.length<12*1024*1024 &&
                new Headers(options.headers).has("X-Attempt") &&
                body.slots.every(({ms,image},i)=>Number.isInteger(ms) && ms>=i*240 && ms<(i+1)*240 &&
                    (image===null?ms===i*240:image.startsWith('data:image/jpeg;base64,')));
            window.gaps=body.slots.filter(slot=>slot.image===null).length;
            if (kind==='real') {
                const response=await send(path,options);
                window.realStatus=response.status;
                return response;
            }
            const rows=body.slots.map(({ms},i)=>({
                ms,stage:i===1?"missing":"ok",status:i===1?"missing":"ok",
                expected:i?[.4,.5]:null,observed:i===1?null:[.5,.5],retain:i>1?.2:null,
                score:i===1?null:i?-2:2,earlier:i>0,current:i===1?null:i===0,
                alone:i===1?null:i===0,reset:i===1?null:i===0,
                quantum:i===1?null:{cosine:.6, simulated:.5999999999999999, difference:1.11e-16,
                    p:.8, se:{16:.2,64:.1,256:.05,1024:.025,4096:.0125,16384:.00625}}
            }));
            window.count=rows.length;
            return Response.json({cut:-.80843,rows});
        };
        true
    `);
    await fit();
    await screenshot('setup');
    await key('\uE004'); // Tab
    assert.ok(await run('getComputedStyle(document.activeElement).outlineStyle!=="none"'));
    assert.equal(await run('uses'), 0);
    async function start(kind) {
        await run(`kind="${kind}"; if(!el("consent").checked) el("consent").click()`);
        await activate('start');
    }
    await start('deny');
    await wait('/denied/i.test(el("status").innerText)');
    await start('late');
    await wait('window.resolveStream');
    await key('\uE00C'); // Escape
    await run('resolveStream(camera())');
    await wait('track.readyState==="ended"');
    assert.ok(await run('!el("consent").checked'));
    console.log('Permission denial, retry and late grant after Escape passed');

    async function capture(kind) {
        await start(kind);
        for (let i=0;i<3;i++) {
            await sleep(330);
            await activate('capture');
        }
        await activate('record');
        await sleep(950);
    }
    await capture('cancel');
    await activate('cancel');
    await wait('track.readyState==="ended"');
    assert.equal(await run('sent'),0);
    await capture('real');
    await activate('stop');
    await wait('window.realStatus && track.readyState==="ended" && !el("consent").checked');
    assert.ok(await run('uploadOK && realStatus===422 && /reference/i.test(el("status").innerText) && el("replay").hidden'));
    console.log('Cancel during capture and real route rejection of synthetic no-face references passed');
    await capture('mock');
    await activate('stop');
    await wait('!el("replay").hidden && track.readyState==="ended"');
    assert.ok(await run('uploadOK && count>=3 && sent===2'));
    await fit();
    await run('el("timeline").focus()');
    await key('\uE011'); // Home
    const answers = () => run('["earlier","usable","current"].map(id=>el(id).innerText).join("|")');
    const initial = await answers();
    assert.equal(initial,'No|Yes|Match');
    assert.ok(await run('el("prev").disabled'));
    await activate('next');
    assert.equal(await answers(),'Yes|No|Withheld');
    await activate('prev');
    assert.equal(await answers(),initial);
    await run('el("quantum").querySelector("summary").focus()');
    await key('\uE007');
    await wait('el("quantum").open && !el("experiment").hidden');
    const cosine = await run('el("cosine").innerText');
    assert.equal(Number(cosine), .6);
    await run(`window.redraws=0;
        new MutationObserver(()=>redraws++).observe(el("sample"),{childList:true,subtree:true,characterData:true});
        el("shots").value="16384";
        el("shots").dispatchEvent(new Event("change"));true`);
    await wait('redraws>0');
    assert.match(await run('el("sample").innerText'), /16384 shots.*standard error 0.0063/);
    await run('window.redraws=0');
    await activate('draw');
    await wait('redraws>0');
    assert.equal(await run('el("cosine").innerText'), cosine);
    assert.equal(await answers(),initial);
    await fit();
    await screenshot('simulation');
    await run('el("timeline").focus()');
    await key('\uE014'); // Right
    assert.equal(await answers(),'Yes|No|Withheld');
    assert.ok(await run('el("experiment").hidden && !el("no-vector").hidden'));
    await key('\uE014');
    assert.equal(await answers(),'Yes|Yes|No match');
    await run('el("quantum").open=false; el("details").open=true');
    assert.equal(await run('el("retain").innerText'),'20.00%');
    assert.equal(await run('el("cut").innerText'),'-0.808430');
    assert.ok(await run('el("timeline").getBoundingClientRect().bottom < innerHeight'));
    await screenshot('measurement');
    assert.ok(await run('!sessionStorage.length && !localStorage.length'));
    await activate('clear');
    assert.ok(await run('el("replay").hidden && !el("consent").checked && !document.querySelector("video").srcObject'));
    console.log('Keyboard, manual Stop, replay, Clear and layouts 320, 1366, 1280 passed');
    // Stall the synthetic tab to force skipped clock bins. Auto-stop must still
    // transfer exactly one bounded burst and represent missed bins as gaps.
    await capture('mock');
    await run('(()=>{const until=performance.now()+620; while(performance.now()<until){} })()');
    await wait('!el("replay").hidden && track.readyState==="ended" && sent===3');
    assert.ok(await run('uploadOK && count===26 && gaps>0'));
    await fit();
    await screenshot('timeline');
    await activate('clear');
    console.log('26-slot auto-stop and delayed capture gaps passed');
    await call('session.end',{});
} finally {
    clearTimeout(timer);
    socket?.close();
    if (fx.exitCode===null && !fx.signalCode) {
        const done=once(fx,'exit');
        fx.kill();
        await done;
    }
    rmSync(profile,{recursive:true,force:true});
}
