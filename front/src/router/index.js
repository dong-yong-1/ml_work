import { createRouter, createWebHistory } from 'vue-router'
import TrainPage from '../views/TrainPage.vue'
import PredictPage from '../views/PredictPage.vue'
import ModelsPage from '../views/ModelsPage.vue'

const routes = [
  { path: '/', redirect: '/train' },
  { path: '/train', name: 'Train', component: TrainPage },
  { path: '/predict', name: 'Predict', component: PredictPage },
  { path: '/models', name: 'Models', component: ModelsPage }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router

