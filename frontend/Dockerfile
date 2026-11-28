FROM node:22-alpine AS build
ARG NPM_REGISTRY=https://registry.npmmirror.com
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --registry="$NPM_REGISTRY" --replace-registry-host=always
COPY . .
RUN npm run build

FROM nginx:stable-alpine
RUN sed -i 's/worker_processes  auto;/worker_processes  2;/' /etc/nginx/nginx.conf
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY nginx.https.conf /etc/nginx/gstride-https.conf
COPY 40-watch-certificates.sh /docker-entrypoint.d/40-watch-certificates.sh
RUN chmod +x /docker-entrypoint.d/40-watch-certificates.sh
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80 443
