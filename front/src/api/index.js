import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000
})

// 训练相关
export const trainAPI = {
  start: (params) => api.post('/train', params),
  getStatus: (jobId) => api.get(`/train/${jobId}/status`),
  getResult: (jobId) => api.get(`/train/${jobId}/result`),
  streamProgress: (jobId) => {
    // 返回 EventSource 用于 SSE
    return new EventSource(`/api/train/${jobId}/stream`)
  }
}

// 预测相关
export const predictAPI = {
  predict: (params) => api.post('/predict', params)
}

// 模型相关
export const modelsAPI = {
  list: () => api.get('/models'),
  getMetrics: (modelId) => api.get(`/metrics/${modelId}`),
  delete: (modelId) => api.delete(`/models/${modelId}`)
}

// 健康检查
export const healthCheck = () => api.get('/health')

export default api

