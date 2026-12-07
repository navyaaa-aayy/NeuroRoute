
# Build the React application.
FROM node:22-alpine AS frontend-build

WORKDIR /app

COPY frontend/package*.json ./

RUN npm ci

COPY frontend/ ./

RUN npm run build


# Serve the production build using Nginx.
FROM nginx:stable-alpine3.24

COPY --from=frontend-build /app/dist /usr/share/nginx/html

COPY frontend/nginx.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 80

# Check that Nginx is serving the frontend.
HEALTHCHECK \
    --interval=30s \
    --timeout=5s \
    --start-period=10s \
    --retries=3 \
    CMD ["sh", "-c", "wget -q -O /dev/null http://127.0.0.1/ || exit 1"]

CMD ["nginx", "-g", "daemon off;"]
