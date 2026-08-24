FROM python:3.12-slim

WORKDIR /app

# Only the built, self-contained dashboard goes into the image -- fonts and data are
# already embedded inline, so nothing else needs to be served or installed.
COPY public/ /app/public/

# Railway injects $PORT at runtime; default to 8080 for local testing.
ENV PORT=8080
EXPOSE 8080

CMD python3 -m http.server ${PORT:-8080} --bind 0.0.0.0 --directory /app/public