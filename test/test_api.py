from pathlib import Path
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel

app = FastAPI()



class User(BaseModel):
    name:str
    age:int

@app.post("/user/add")
def user_add(user:User):
    print(f"接收到的JSON参数：{user}")
    return user


@app.get("/user/search")
def search(name:str):
    print(f"查询到的name是：{name}")
    return {
        "name":name
    }


@app.post("/user/login")
def login(acct:str,pwd:str):
    print(f"{acct}-{pwd}")
    return {
        "acct":acct,
        "pwd":pwd
    }

@app.get("/user/show/{id}/{name}")
def show(id:str,name:str):
    print(f"{id}-{name}")
    return {
        "acct":id,
        "pwd":name
    }


@app.post("/file/upload")
async def upload(file:UploadFile):

    local_file_path:Path = Path().parent / file.filename
    content = await file.read()
    local_file_path.write_bytes(content)

    return  None


if __name__ == '__main__':
    import uvicorn
    from app.shared.config.settings_config  import settings
    uvicorn.run(app, host=settings.app_host, port=settings.import_app_port)