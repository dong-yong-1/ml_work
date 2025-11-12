<template>
  <div class="predict-page">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>情感预测</span>
        </div>
      </template>

      <el-form :model="form" label-width="120px">
        <el-form-item label="选择模型">
          <el-select 
            v-model="selectedModelId" 
            placeholder="请选择已训练的模型"
            style="width: 100%"
            filterable
            @change="handleModelChange"
            clearable
          >
            <el-option-group label="深度学习模型" v-if="dlModels.length > 0">
              <el-option
                v-for="model in dlModels"
                :key="model.model_id"
                :label="`${model.algorithm.toUpperCase()} (准确率: ${(model.best_val_acc * 100).toFixed(2)}%)`"
                :value="model.model_id"
              >
                <span style="float: left">{{ model.algorithm.toUpperCase() }}</span>
                <span style="float: right; color: #8492a6; font-size: 13px">
                  {{ (model.best_val_acc * 100).toFixed(2) }}% | {{ model.created_at }}
                </span>
              </el-option>
            </el-option-group>
            <el-option-group label="机器学习模型" v-if="mlModels.length > 0">
              <el-option
                v-for="model in mlModels"
                :key="model.model_id"
                :label="`${model.algorithm.toUpperCase()} (准确率: ${(model.best_val_acc * 100).toFixed(2)}%)`"
                :value="model.model_id"
              >
                <span style="float: left">{{ model.algorithm.toUpperCase() }}</span>
                <span style="float: right; color: #8492a6; font-size: 13px">
                  {{ (model.best_val_acc * 100).toFixed(2) }}% | {{ model.created_at }}
                </span>
              </el-option>
            </el-option-group>
          </el-select>
          <el-button 
            size="small" 
            style="margin-left: 10px" 
            @click="loadModels"
            :loading="loadingModels"
          >
            刷新列表
          </el-button>
        </el-form-item>

        <el-form-item label="框架">
          <el-radio-group v-model="form.framework" @change="handleFrameworkChange">
            <el-radio label="dl">深度学习</el-radio>
            <el-radio label="ml">机器学习</el-radio>
          </el-radio-group>
        </el-form-item>

        <el-form-item label="模型架构" v-if="form.framework === 'dl'">
          <el-select v-model="form.arch" style="width: 200px">
            <el-option label="MLP" value="mlp" />
            <el-option label="CNN" value="cnn" />
            <el-option label="LSTM" value="lstm" />
            <el-option label="BiLSTM" value="bilstm" />
          </el-select>
        </el-form-item>

        <el-form-item label="模型路径">
          <el-input 
            v-model="form.model_path" 
            placeholder="选择上方模型后自动填充，或手动输入路径"
            :disabled="!!selectedModelId"
          />
        </el-form-item>

        <el-form-item label="评论文本">
          <el-input
            v-model="form.text"
            type="textarea"
            :rows="4"
            placeholder="请输入中文评论，例如：这部电影真的很好看，演员演技在线"
          />
        </el-form-item>

        <el-form-item>
          <el-button type="primary" @click="handlePredict" :loading="predicting">
            预测
          </el-button>
          <el-button @click="clearResult">清空</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 预测结果 -->
    <el-card v-if="result" style="margin-top: 20px">
      <template #header>
        <div class="card-header">
          <span>预测结果</span>
        </div>
      </template>
      <div>
        <p><strong>情感:</strong> 
          <el-tag :type="result.pred === 0 ? 'success' : 'danger'" size="large">
            {{ result.pred === 0 ? '正向' : '负向' }}
          </el-tag>
        </p>
        <p v-if="result.probs">
          <strong>置信度:</strong> 
          正向: {{ (result.probs[0] * 100).toFixed(2) }}%, 
          负向: {{ (result.probs[1] * 100).toFixed(2) }}%
        </p>
        <el-progress
          v-if="result.probs"
          :percentage="result.probs[0] * 100"
          :color="result.pred === 0 ? '#67c23a' : '#f56c6c'"
          style="margin-top: 10px"
        />
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { predictAPI, modelsAPI } from '../api'
import { ElMessage } from 'element-plus'

const route = useRoute()

const form = reactive({
  framework: 'dl',
  arch: 'bilstm',
  model_path: '',
  text: ''
})

const predicting = ref(false)
const result = ref(null)
const selectedModelId = ref('')
const allModels = ref([])
const loadingModels = ref(false)

const dlModels = computed(() => {
  return allModels.value.filter(m => m.framework === 'dl')
})

const mlModels = computed(() => {
  return allModels.value.filter(m => m.framework === 'ml')
})

const loadModels = async () => {
  loadingModels.value = true
  try {
    const res = await modelsAPI.list()
    allModels.value = res.data.models || []
    if (allModels.value.length === 0) {
      ElMessage.warning('暂无已训练的模型，请先训练模型')
    }
  } catch (err) {
    ElMessage.error('加载模型列表失败')
  } finally {
    loadingModels.value = false
  }
}

const handleModelChange = (modelId) => {
  if (!modelId) {
    form.model_path = ''
    return
  }
  const model = allModels.value.find(m => m.model_id === modelId)
  if (model) {
    form.framework = model.framework
    form.arch = model.algorithm
    form.model_path = model.artifacts?.model_path || ''
    ElMessage.success(`已选择模型: ${model.algorithm.toUpperCase()}`)
  }
}

const handleFrameworkChange = () => {
  // 切换框架时，如果当前选择的模型不匹配，清空选择
  if (selectedModelId.value) {
    const model = allModels.value.find(m => m.model_id === selectedModelId.value)
    if (model && model.framework !== form.framework) {
      selectedModelId.value = ''
      form.model_path = ''
    }
  }
}

const handlePredict = async () => {
  if (!form.text.trim()) {
    ElMessage.warning('请输入评论文本')
    return
  }
  predicting.value = true
  try {
    const params = {
      framework: form.framework,
      text: form.text
    }
    if (form.framework === 'dl') {
      params.arch = form.arch
    }
    if (form.model_path) {
      params.model_path = form.model_path
    }
    const res = await predictAPI.predict(params)
    result.value = res.data
    ElMessage.success('预测完成')
  } catch (err) {
    ElMessage.error(err.response?.data?.detail || '预测失败')
  } finally {
    predicting.value = false
  }
}

const clearResult = () => {
  result.value = null
  form.text = ''
}

onMounted(async () => {
  // 先加载模型列表
  await loadModels()
  
  // 从路由参数加载模型信息
  if (route.query.model_path) {
    form.model_path = route.query.model_path
    // 尝试找到对应的模型ID
    const matchedModel = allModels.value.find(m => 
      m.artifacts?.model_path === route.query.model_path
    )
    if (matchedModel) {
      selectedModelId.value = matchedModel.model_id
      form.framework = matchedModel.framework
      form.arch = matchedModel.algorithm
    }
  }
  if (route.query.framework) {
    form.framework = route.query.framework
  }
  if (route.query.arch) {
    form.arch = route.query.arch
  }
})
</script>

<style scoped>
.predict-page {
  max-width: 800px;
  margin: 0 auto;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>

