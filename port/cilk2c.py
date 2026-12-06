#!/usr/bin/env python3
"""Mechanical port of Cilk Plus array notation ([vALL], [:], __sec_reduce_add) to plain C loops.
Usage: cilk2c.py srcdir outdir"""
import re,sys,os,shutil
KEY=re.compile(r'\[vALL\]|\[:\]')
def has(s): return bool(KEY.search(s))
def conv(s): return KEY.sub('[_i]',s)
def match(s,i,o,c):
    d=0
    while i<len(s):
        ch=s[i]
        if ch==o: d+=1
        elif ch==c:
            d-=1
            if d==0: return i
        i+=1
    raise ValueError('unbalanced')
def skipws(s,i):
    while i<len(s):
        if s[i].isspace(): i+=1
        elif s.startswith('//',i):
            j=s.find('\n',i); i=len(s) if j<0 else j
        elif s.startswith('/*',i): i=s.find('*/',i)+2
        else: break
    return i
def stmt_end(s,i):
    """end index (exclusive) of simple statement starting at i"""
    d=0
    while i<len(s):
        ch=s[i]
        if ch in '([': d+=1
        elif ch in ')]': d-=1
        elif ch==';' and d==0: return i+1
        elif s.startswith('//',i): i=s.find('\n',i); continue
        i+=1
    raise ValueError('no ;')
def parse_stmt(s,i):
    """return end of statement at i (handles if/else/while/for/blocks)"""
    i=skipws(s,i)
    if s[i]=='{': return match(s,i,'{','}')+1
    m=re.compile(r'(if|while|for)\b').match(s,i)
    if m:
        p=skipws(s,m.end()); e=match(s,p,'(',')')+1
        e=parse_stmt(s,e)
        if m.group(1)=='if':
            j=skipws(s,e)
            if re.compile(r'else\b').match(s,j):
                e=parse_stmt(s,j+4)
        return e
    return stmt_end(s,i)
def is_header_vec(s,i):
    m=re.compile(r'(if|while)\b').match(s,i)
    if not m: return None
    p=skipws(s,m.end()); e=match(s,p,'(',')')+1
    return has(s[p:e])
def block_items(s,a,b,out,depth_names):
    """process s[a:b] as sequence of statements; append to out"""
    i=a
    while i<b:
        j=skipws(s,i)
        out.append(O[i:j]); i=j
        if i>=b: break
        # preprocessor lines
        if s[i]=='#':
            e=s.find('\n',i); e=b if e<0 else e
            while s[e-1]=='\\': e=s.find('\n',e+1)
            out.append(O[i:e]); i=e; continue
        if s[i]=='{':
            e=match(s,i,'{','}')
            out.append('{'); block_items(s,i+1,e,out,depth_names); out.append('}'); i=e+1; continue
        m=re.compile(r'(if|while|for)\b').match(s,i)
        try: e=parse_stmt(s,i)
        except Exception: e=b
        text=s[i:e]
        if m:
            # collect chain pieces: (kind, hdr_start, hdr_end, body_start, body_end)
            pieces=[];q=i;vec=False;ok=True
            while True:
                mm=re.compile(r'(if|while|for)\b').match(s,q)
                p0=skipws(s,mm.end()); h=match(s,p0,'(',')')+1
                be=parse_stmt(s,h)
                pieces.append((q,p0,h,skipws(s,h),be))
                if mm.group(1)!='for' and has(s[p0:h]): vec=True
                nxt=skipws(s,be)
                if mm.group(1)=='if' and re.compile(r'else\b').match(s,nxt):
                    k=skipws(s,nxt+4)
                    if re.compile(r'if\b').match(s,k): 
                        pieces.append(('else',nxt,k)); q=k; continue
                    pieces.append(('elsebody',nxt,k,parse_stmt(s,k))); break
                break
            if not vec:
                # scalar headers: emit structure, recurse into bodies
                last=i
                for pc in pieces:
                    if pc[0]=='else':
                        out.append(O[last:pc[2]]); last=pc[2]; continue
                    if pc[0]=='elsebody':
                        out.append(O[last:pc[2]]); body_s,body_e=pc[2],pc[3]
                        bs=skipws(s,body_s)
                        if s[bs]=='{':
                            out.append(O[body_s:bs]); out.append('{'); block_items(s,bs+1,match(s,bs,'{','}'),out,None); out.append('}')
                        else: block_items(s,bs,body_e,out,None)
                        last=body_e; continue
                    q0,p0,h,bs,be=pc
                    out.append(O[last:h])
                    if s[bs]=='{':
                        out.append(O[h:bs]); out.append('{'); block_items(s,bs+1,match(s,bs,'{','}'),out,None); out.append('}')
                    else:
                        out.append(O[h:bs]); block_items(s,bs,be,out,None)
                    last=be
                i=last; continue
        if has(text) or '__sec_reduce_add' in text:
            out.append('for(int _i=0;_i<VLENGTH;_i++){ '+conv(O[i:e])+' }')
        else:
            out.append(O[i:e])
        i=e
def mask(s):
    o=list(s);i=0;n=len(s)
    while i<n:
        if s.startswith('//',i):
            j=s.find('\n',i); j=n if j<0 else j
            for k in range(i,j): o[k]=' '
            i=j
        elif s.startswith('/*',i):
            j=s.find('*/',i)+2
            for k in range(i,j):
                if o[k]!='\n': o[k]=' '
            i=j
        elif s[i] in '"\'':
            q=s[i];j=i+1
            while s[j]!=q:
                j+=2 if s[j]=='\\' else 1
            for k in range(i+1,j): o[k]=' '
            i=j+1
        else: i+=1
    return ''.join(o)
O=None
def process(src):
    global O
    src=re.sub(r'__sec_reduce_add\(\s*([A-Za-z_][\w\.>\-]*)\[vALL\]\s*\)',r'SEC_ADD(\1)',src)
    O=src; src=mask(src)
    # find function bodies: a line starting at col 0 with '{' after ')' ; simply process each top-level {...}
    out=[];i=0;n=len(src)
    while i<n:
        j=src.find('{',i)
        if j<0: out.append(O[i:]);break
        # only treat as function body if preceded (ignoring ws) by ')'
        k=j-1
        while k>=0 and src[k].isspace(): k-=1
        if src[k]!=')':
            # struct/enum/initialiser: copy through matching brace
            e=match(src,j,'{','}')+1; out.append(O[i:e]); i=e; continue
        e=match(src,j,'{','}')
        out.append(O[i:j+1]); block_items(src,j+1,e,out,None); out.append('}'); i=e+1
    return ''.join(out)
if __name__=='__main__':
    sd,od=sys.argv[1:3]
    if os.path.exists(od): shutil.rmtree(od)
    shutil.copytree(sd,od)
    for root,_,fs in os.walk(od):
        for f in fs:
            if f.endswith('.c'):
                p=os.path.join(root,f); s=open(p,encoding='latin-1').read()
                if has(s) or '__sec_reduce' in s:
                    open(p,'w',encoding='latin-1').write(process(s))
