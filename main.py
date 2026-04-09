import uvicorn

def main():
    print("Hello from gem-seeker!")
    uvicorn.run('src.server:app', host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
