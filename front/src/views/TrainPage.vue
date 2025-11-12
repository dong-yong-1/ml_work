<template>
  <div class="train-page">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>模型训练</span>
        </div>
      </template>

      <el-form :model="form" label-width="140px" :rules="rules" ref="formRef">
        <el-tabs v-model="activeTab">
          <el-tab-pane label="基础配置" name="basic">
            <el-form-item label="框架" prop="framework">
              <el-radio-group v-model="form.framework">
                <el-radio label="dl">深度学习 (PyTorch)</el-radio>
                <el-radio label="ml">机器学习 (sklearn)</el-radio>
              </el-radio-group>
            </el-form-item>

            <el-form-item label="算法" prop="algorithm">
              <el-select v-model="form.algorithm" style="width: 200px">
                <el-option
                  v-for="algo in algorithmOptions"
                  :key="algo.value"
                  :label="algo.label"
                  :value="algo.value"
                />
              </el-select>
            </el-form-item>

            <el-form-item label="随机种子" prop="seed">
              <el-input-number v-model="form.seed" :min="1" :max="9999" />
            </el-form-item>
          </el-tab-pane>

          <el-tab-pane label="深度学习参数" name="dl" v-if="form.framework === 'dl'">
            <el-form-item label="训练轮数" prop="epochs">
              <el-input-number v-model="form.epochs" :min="1" :max="100" />
            </el-form-item>
            <el-form-item label="批次大小" prop="batch_size">
              <el-input-number v-model="form.batch_size" :min="8" :max="512" />
            </el-form-item>
            <el-form-item label="最大序列长度" prop="max_len">
              <el-input-number v-model="form.max_len" :min="10" :max="200" />
            </el-form-item>
            <el-form-item label="学习率" prop="lr">
              <el-input-number v-model="form.lr" :min="0.0001" :max="0.1" :step="0.0001" :precision="4" />
            </el-form-item>
            <el-form-item label="最小词频" prop="min_freq">
              <el-input-number v-model="form.min_freq" :min="1" :max="10" />
            </el-form-item>
            <el-form-item label="最大词表大小" prop="max_size">
              <el-input-number v-model="form.max_size" :min="1000" :max="100000" />
            </el-form-item>
          </el-tab-pane>

          <el-tab-pane label="机器学习参数" name="ml" v-if="form.framework === 'ml'">
            <el-form-item label="N-gram 最大" prop="ngram_max">
              <el-input-number v-model="form.ngram_max" :min="1" :max="3" />
            </el-form-item>
            <el-form-item label="最小文档频率" prop="min_df">
              <el-input-number v-model="form.min_df" :min="1" :max="10" />
            </el-form-item>
            <el-form-item label="最大特征数" prop="max_features">
              <el-input-number v-model="form.max_features" :min="1000" :max="200000" />
            </el-form-item>
            <el-form-item label="网格搜索" prop="grid">
              <el-switch v-model="form.grid" />
            </el-form-item>
          </el-tab-pane>
        </el-tabs>

        <el-form-item>
          <el-button type="primary" @click="handleStartTrain" :loading="training">
            {{ training ? '训练中...' : '开始训练' }}
          </el-button>
          <el-button @click="resetForm">重置</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 训练状态 -->
    <el-card v-if="currentJobId" style="margin-top: 20px">
      <template #header>
        <div class="card-header">
          <span>训练状态</span>
          <el-button size="small" @click="checkStatus">刷新状态</el-button>
        </div>
      </template>
      <div>
        <p><strong>任务ID:</strong> {{ currentJobId }}</p>
        <p><strong>状态:</strong> 
          <el-tag :type="statusTagType">{{ jobStatus.status || 'unknown' }}</el-tag>
        </p>
        <p v-if="jobStatus.message"><strong>消息:</strong> {{ jobStatus.message }}</p>
        
        <!-- 实时进度显示 -->
        <div v-if="jobStatus.progress && jobStatus.status === 'running'" style="margin-top: 20px">
          <el-divider>训练进度</el-divider>
          <div v-if="jobStatus.progress.status === 'training'">
            <p><strong>当前Epoch:</strong> {{ jobStatus.progress.epoch }} / {{ jobStatus.progress.total_epochs }}</p>
            <p><strong>当前Batch:</strong> {{ jobStatus.progress.batch_idx }} / {{ jobStatus.progress.total_batches }}</p>
            <el-progress 
              :percentage="Math.round(((jobStatus.progress.epoch - 1) / jobStatus.progress.total_epochs * 100) + 
                (jobStatus.progress.batch_idx / jobStatus.progress.total_batches / jobStatus.progress.total_epochs * 100))"
              :status="jobStatus.status === 'running' ? 'active' : undefined"
            />
            <p style="margin-top: 10px"><strong>训练损失:</strong> {{ jobStatus.progress.train_loss?.toFixed(4) || '-' }}</p>
          </div>
          <div v-else-if="jobStatus.progress.status === 'epoch_complete'">
            <p><strong>Epoch {{ jobStatus.progress.epoch }} 完成</strong></p>
            <p><strong>训练损失:</strong> {{ jobStatus.progress.train_loss?.toFixed(4) || '-' }}</p>
            <p><strong>验证损失:</strong> {{ jobStatus.progress.val_loss?.toFixed(4) || '-' }}</p>
            <p><strong>验证准确率:</strong> {{ (jobStatus.progress.val_acc * 100)?.toFixed(2) || '-' }}%</p>
            <p v-if="jobStatus.progress.best_val_acc"><strong>最佳验证准确率:</strong> {{ (jobStatus.progress.best_val_acc * 100)?.toFixed(2) }}%</p>
            <el-progress 
              :percentage="Math.round((jobStatus.progress.epoch / jobStatus.progress.total_epochs) * 100)"
              status="success"
            />
          </div>
        </div>
      </div>
    </el-card>

    <!-- 训练结果图表 -->
    <el-card v-if="historyData" style="margin-top: 20px">
      <template #header>
        <div class="card-header">
          <span>训练曲线</span>
        </div>
      </template>
      <div style="height: 400px">
        <v-chart :option="chartOption" style="height: 100%" />
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { ref, reactive, computed, watch, onUnmounted } from 'vue'
import { trainAPI } from '../api'
import { ElMessage } from 'element-plus'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import { TitleComponent, TooltipComponent, LegendComponent, GridComponent } from 'echarts/components'
import VChart, { THEME_KEY } from 'vue-echarts'

use([CanvasRenderer, LineChart, TitleComponent, TooltipComponent, LegendComponent, GridComponent])

const formRef = ref(null)
const activeTab = ref('basic')
const training = ref(false)
const currentJobId = ref('')
const jobStatus = reactive({ status: '', message: '', progress: null })
const historyData = ref(null)
let statusTimer = null

const form = reactive({
  framework: 'dl',
  algorithm: 'bilstm',
  seed: 42,
  epochs: 3,
  batch_size: 64,
  max_len: 70,
  lr: 0.002,
  min_freq: 2,
  max_size: 50000,
  ngram_max: 1,
  min_df: 2,
  max_features: 80000,
  grid: false,
  train_path: '../data/input/training_set.txt',
  val_path: '../data/input/validation_set.txt'
})

const algorithmOptions = computed(() => {
  if (form.framework === 'dl') {
    return [
      { label: 'MLP (多层感知机)', value: 'mlp' },
      { label: 'CNN (卷积神经网络)', value: 'cnn' },
      { label: 'LSTM (长短期记忆)', value: 'lstm' },
      { label: 'BiLSTM (双向LSTM)', value: 'bilstm' }
    ]
  } else {
    return [
      { label: '朴素贝叶斯', value: 'nb' },
      { label: '决策树', value: 'dt' },
      { label: 'KNN', value: 'knn' },
      { label: 'SVM', value: 'svm' }
    ]
  }
})

const rules = {
  framework: [{ required: true, message: '请选择框架', trigger: 'change' }],
  algorithm: [{ required: true, message: '请选择算法', trigger: 'change' }]
}

const statusTagType = computed(() => {
  const s = jobStatus.status
  if (s === 'finished') return 'success'
  if (s === 'running') return 'warning'
  if (s === 'failed') return 'danger'
  return 'info'
})

const chartOption = computed(() => {
  if (!historyData.value) return {}
  const h = historyData.value
  return {
    title: { text: '训练曲线' },
    tooltip: { trigger: 'axis' },
    legend: { data: ['训练损失', '验证损失', '验证准确率'] },
    xAxis: {
      type: 'category',
      data: h.train_loss?.map((_, i) => `Epoch ${i + 1}`) || []
    },
    yAxis: [
      { type: 'value', name: '损失', position: 'left' },
      { type: 'value', name: '准确率', position: 'right', min: 0, max: 1 }
    ],
    series: [
      {
        name: '训练损失',
        type: 'line',
        data: h.train_loss || [],
        yAxisIndex: 0
      },
      {
        name: '验证损失',
        type: 'line',
        data: h.val_loss || [],
        yAxisIndex: 0
      },
      {
        name: '验证准确率',
        type: 'line',
        data: h.val_acc || [],
        yAxisIndex: 1
      }
    ]
  }
})

const handleStartTrain = async () => {
  try {
    await formRef.value.validate()
    training.value = true
    const res = await trainAPI.start(form)
    currentJobId.value = res.data.job_id
    jobStatus.status = 'running'
    ElMessage.success('训练任务已启动')
    startStatusPolling()
  } catch (err) {
    ElMessage.error(err.response?.data?.detail || '启动训练失败')
    training.value = false
  }
}

const checkStatus = async () => {
  if (!currentJobId.value) return
  try {
    const res = await trainAPI.getStatus(currentJobId.value)
    Object.assign(jobStatus, res.data)
    if (jobStatus.status === 'finished') {
      stopStatusPolling()
      training.value = false
      loadResult()
    } else if (jobStatus.status === 'failed') {
      stopStatusPolling()
      training.value = false
    } else if (jobStatus.status === 'running' && jobStatus.progress) {
      // 实时更新进度（如果使用轮询模式）
      // SSE模式会在onmessage中处理
    }
  } catch (err) {
    ElMessage.error('查询状态失败')
  }
}

const loadResult = async () => {
  try {
    const res = await trainAPI.getResult(currentJobId.value)
    // 如果 result 中有 history，直接使用；否则尝试从 artifacts 中的 history_json 加载
    if (res.data.history) {
      historyData.value = res.data.history
    } else if (res.data.artifacts?.history_json) {
      // 从文件 URL 加载历史数据
      try {
        const histUrl = res.data.artifacts.history_json
        // 处理 /files/ 路径，转换为实际 API 路径
        const apiUrl = histUrl.startsWith('/files/') ? histUrl : (histUrl.startsWith('/') ? histUrl : `/api${histUrl}`)
        const histRes = await fetch(apiUrl)
        if (histRes.ok) {
          historyData.value = await histRes.json()
        }
      } catch (e) {
        console.error('Failed to load history from file:', e)
      }
    }
    if (res.data.best_val_acc !== undefined) {
      ElMessage.success(`训练完成！最佳验证准确率: ${(res.data.best_val_acc * 100).toFixed(2)}%`)
    } else {
      ElMessage.success('训练完成！')
    }
  } catch (err) {
    ElMessage.error('加载结果失败: ' + (err.response?.data?.detail || err.message))
  }
}

let eventSource = null

const startStatusPolling = () => {
  // 使用 SSE 实时接收进度
  if (currentJobId.value) {
    eventSource = trainAPI.streamProgress(currentJobId.value)
    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        if (data.final) {
          // 训练完成
          eventSource.close()
          eventSource = null
          training.value = false
          if (data.status === 'finished') {
            loadResult()
          }
        } else if (data.progress) {
          // 更新进度信息
          jobStatus.status = data.status
          jobStatus.message = data.message
          jobStatus.progress = data.progress
          // 可以在这里更新进度条等UI元素
          const progress = data.progress
          if (progress.status === 'epoch_complete') {
            // Epoch完成，可以更新图表
            console.log('Epoch completed:', progress)
          }
        } else {
          // 更新状态消息
          jobStatus.status = data.status
          jobStatus.message = data.message
        }
      } catch (err) {
        console.error('Failed to parse SSE data:', err)
      }
    }
    eventSource.onerror = (err) => {
      console.error('SSE error:', err)
      eventSource.close()
      eventSource = null
      // 回退到轮询模式
      statusTimer = setInterval(checkStatus, 2000)
    }
  } else {
    // 如果没有jobId，使用轮询
    statusTimer = setInterval(checkStatus, 2000)
  }
}

const stopStatusPolling = () => {
  if (eventSource) {
    eventSource.close()
    eventSource = null
  }
  if (statusTimer) {
    clearInterval(statusTimer)
    statusTimer = null
  }
}

const resetForm = () => {
  formRef.value?.resetFields()
  currentJobId.value = ''
  jobStatus.status = ''
  jobStatus.message = ''
  jobStatus.progress = null
  historyData.value = null
  stopStatusPolling()
}

watch(() => form.framework, () => {
  if (form.framework === 'dl') {
    form.algorithm = 'bilstm'
  } else {
    form.algorithm = 'svm'
  }
})

onUnmounted(() => {
  stopStatusPolling()
})
</script>

<style scoped>
.train-page {
  max-width: 1200px;
  margin: 0 auto;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>

