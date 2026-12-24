from fastapi  import FastAPI

app = FastAPI()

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



if __name__ == '__main__':
    import uvicorn
    from app.shared.config.settings_config  import settings
    uvicorn.run(app, host=settings.app_host, port=settings.import_app_port)