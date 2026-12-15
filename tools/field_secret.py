"""Per-user DPAPI storage outside the project. No plaintext file or login arguments."""
import ctypes as ct
from ctypes import wintypes as w
import json
import os
from pathlib import Path

STORE=Path(os.environ["LOCALAPPDATA"])/"SOPReview"/"cameras.dpapi"

class Blob(ct.Structure):
    _fields_=[("length",w.DWORD),("data",ct.c_void_p)]

def crypt(data,unlock=False):
    buf=ct.create_string_buffer(data)
    source=Blob(len(data),ct.addressof(buf))
    output=Blob()
    library=ct.WinDLL("crypt32",use_last_error=True)
    action=library.CryptUnprotectData if unlock else library.CryptProtectData
    action.argtypes=[ct.POINTER(Blob),ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,w.DWORD,ct.POINTER(Blob)]
    action.restype=w.BOOL
    if not action(ct.byref(source),None,None,None,None,1,ct.byref(output)):
        raise ct.WinError(ct.get_last_error())
    try:return ct.string_at(output.data,output.length)
    finally:
        ct.memset(output.data,0,output.length)
        ct.windll.kernel32.LocalFree(ct.c_void_p(output.data))

def save(user,password):
    if not user or not password: raise ValueError("请输入共用的用户名和密码")
    sealed=crypt(json.dumps([user,password]).encode())
    STORE.parent.mkdir(exist_ok=True,parents=True)
    tmp=STORE.with_suffix(".new")
    tmp.write_bytes(sealed)
    tmp.replace(STORE)

def load():
    if not STORE.exists():return "",""
    return tuple(json.loads(crypt(STORE.read_bytes(),True)))

def forget():
    STORE.unlink(missing_ok=True)

if __name__=="__main__":
    import getpass
    name=input("Shared username: ").strip()
    pwd=getpass.getpass("Shared password (hidden): ")
    save(name,pwd)
    assert load()==(name,pwd) and pwd.encode() not in STORE.read_bytes()
    print("DPAPI verified")
