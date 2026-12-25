'use strict';
// Cache only the app's public assets; all news/content uses network first.
const CACHE='edgeopen-public-v2';
const ASSETS=['./','index.html','engineering-hub.html','news.html','research.html','gpu-internals.html','hardware.html','benchmarks.html','open-source.html','learning.html','quantized-llm-guide.html','about.html','privacy.html','daily-news.json','manifest.webmanifest','icon-192.png','icon-512.png'].map(p=>new URL(p,self.registration.scope).href);
const PATHS=new Set(ASSETS.map(p=>new URL(p).pathname));
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(c=>c.addAll(ASSETS)).then(()=>self.skipWaiting())));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('edgeopen-public-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{
  const req=event.request,u=new URL(req.url);
  if(req.method!=='GET'||u.origin!==self.location.origin||!PATHS.has(u.pathname))return;
  event.respondWith((async()=>{
    const cache=await caches.open(CACHE),key=u.origin+u.pathname;
    try {
      const response=await fetch(req);
      if(response.ok && response.type==='basic') await cache.put(key,response.clone());
      return response;
    } catch {
      const hit=await cache.match(key);
      if(hit)return hit;
      if(req.mode==='navigate') return new Response('<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Offline</title><body style="font:18px system-ui;background:#0f172a;color:#fff;padding:24px"><h1>You are offline</h1><p>Reconnect to load EdgeOpen.AI for the first time.</p><a style="color:#38bdf8" href="./">Return to dashboard</a></body></html>',{headers:{'Content-Type':'text/html;charset=utf-8'},status:503});
      return new Response('Offline',{status:503});
    }
  })());
});
