<template>
  <div class="models-page">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>模型列表</span>
          <el-button size="small" @click="loadModels">刷新</el-button>
        </div>
      </template>

      <el-table :data="models" style="width: 100%" v-loading="loading">
        <el-table-column prop="model_id" label="模型ID" width="200" />
        <el-table-column prop="framework" label="框架" width="100">
          <template #default="{ row }">
            <el-tag :type="row.framework === 'dl' ? 'primary' : 'success'">
              {{ row.framework === 'dl' ? 'DL' : 'ML' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="algorithm" label="算法" width="120" />
        <el-table-column prop="best_val_acc" label="最佳准确率" width="120">
          <template #default="{ row }">
            {{ row.best_val_acc ? (row.best_val_acc * 100).toFixed(2) + '%' : '-' }}
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" width="180" />
        <el-table-column label="操作" width="250">
          <template #default="{ row }">
            <el-button size="small" @click="viewMetrics(row.model_id)">查看指标</el-button>
            <el-button size="small" type="primary" @click="useModel(row)">使用</el-button>
            <el-button size="small" type="danger" @click="() => handleDelete(row.model_id)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 指标详情对话框 -->
    <el-dialog v-model="metricsVisible" title="模型指标" width="1000px" @opened="handleDialogOpened">
      <div v-if="metricsData">
        <el-descriptions :column="2" border>
          <el-descriptions-item label="模型ID">{{ metricsData.model_id }}</el-descriptions-item>
          <el-descriptions-item label="最佳验证准确率">{{ (metricsData.best_val_acc * 100).toFixed(2) }}%</el-descriptions-item>
        </el-descriptions>

        <!-- DL模型：训练曲线和训练图像 -->
        <div v-if="metricsData.framework === 'dl'">
          <el-divider>训练曲线</el-divider>
          <div v-if="metricsData.history" style="height: 400px; margin-top: 20px">
            <v-chart 
              :option="metricsChartOption" 
              style="height: 100%; width: 100%" 
              :key="chartKey"
              v-if="chartReady"
            />
          </div>
          <div v-else>
            <el-empty description="无训练历史数据" />
          </div>
          <el-divider>训练图像</el-divider>
          <div v-if="metricsData.artifacts?.history_png" style="text-align: center; margin-top: 20px">
            <img :src="metricsData.artifacts.history_png" alt="训练曲线" style="max-width: 100%; height: auto;" />
          </div>
        </div>

        <!-- ML模型：混淆矩阵和分类报告 -->
        <div v-if="metricsData.framework === 'ml'">
          <el-divider>混淆矩阵</el-divider>
          <div v-if="metricsData.confusion_matrix && metricsData.confusion_matrix.matrix" style="height: 400px; margin-top: 20px">
            <v-chart 
              :option="cmChartOption" 
              style="height: 100%; width: 100%" 
              :key="chartKey"
              v-if="chartReady"
            />
          </div>
          <div v-else-if="metricsData.artifacts?.cm_png" style="text-align: center; margin-top: 20px">
            <img :src="metricsData.artifacts.cm_png" alt="混淆矩阵" style="max-width: 100%; height: auto;" />
          </div>
          <div v-else style="margin-top: 20px">
            <el-alert
              title="混淆矩阵数据未找到"
              type="warning"
              :closable="false"
            >
              <template #default>
                <p>调试信息：</p>
                <p>confusion_matrix: {{ metricsData.confusion_matrix ? '存在' : '不存在' }}</p>
                <p v-if="metricsData.confusion_matrix">matrix: {{ metricsData.confusion_matrix.matrix ? '存在' : '不存在' }}</p>
                <p>artifacts.cm_png: {{ metricsData.artifacts?.cm_png || '不存在' }}</p>
              </template>
            </el-alert>
          </div>

          <el-divider>分类报告</el-divider>
          <div v-if="metricsData.classification_report" style="margin-top: 20px">
            <el-table :data="reportTableData" border style="width: 100%">
              <el-table-column prop="metric" label="指标" width="120" />
              <el-table-column prop="precision" label="精确率" width="120" />
              <el-table-column prop="recall" label="召回率" width="120" />
              <el-table-column prop="f1" label="F1分数" width="120" />
              <el-table-column prop="support" label="支持数" width="120" />
            </el-table>
            <div style="margin-top: 20px">
              <p><strong>宏平均:</strong> 精确率={{ (metricsData.classification_report['macro avg']?.precision || 0).toFixed(4) }}, 
              召回率={{ (metricsData.classification_report['macro avg']?.recall || 0).toFixed(4) }}, 
              F1={{ (metricsData.classification_report['macro avg']?.['f1-score'] || 0).toFixed(4) }}</p>
              <p><strong>加权平均:</strong> 精确率={{ (metricsData.classification_report['weighted avg']?.precision || 0).toFixed(4) }}, 
              召回率={{ (metricsData.classification_report['weighted avg']?.recall || 0).toFixed(4) }}, 
              F1={{ (metricsData.classification_report['weighted avg']?.['f1-score'] || 0).toFixed(4) }}</p>
              <p><strong>准确率:</strong> {{ (metricsData.classification_report.accuracy || 0).toFixed(4) }}</p>
            </div>
          </div>
          <div v-else>
            <el-empty description="无分类报告数据" />
          </div>
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, nextTick } from 'vue'
import { modelsAPI } from '../api'
import { ElMessage } from 'element-plus'
import { ElMessageBox } from 'element-plus'
import { useRouter } from 'vue-router'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart, HeatmapChart } from 'echarts/charts'
import { TitleComponent, TooltipComponent, LegendComponent, GridComponent, VisualMapComponent } from 'echarts/components'
import VChart, { THEME_KEY } from 'vue-echarts'

use([CanvasRenderer, LineChart, HeatmapChart, TitleComponent, TooltipComponent, LegendComponent, GridComponent, VisualMapComponent])

const router = useRouter()
const loading = ref(false)
const models = ref([])
const metricsVisible = ref(false)
const metricsData = ref(null)
const chartReady = ref(false)
const chartKey = ref(0)

const metricsChartOption = computed(() => {
  if (!metricsData.value?.history) return {}
  const h = metricsData.value.history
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

const cmChartOption = computed(() => {
  if (!metricsData.value?.confusion_matrix) {
    console.log('No confusion matrix data:', metricsData.value)
    return {}
  }
  const cm = metricsData.value.confusion_matrix
  console.log('Confusion matrix data:', cm)
  const matrix = cm.matrix || []
  const labels = cm.labels || ['正向', '负向']
  
  if (!matrix || matrix.length === 0) {
    console.warn('Empty confusion matrix')
    return {}
  }
  
  // 转换为ECharts热力图格式
  const data = []
  for (let i = 0; i < matrix.length; i++) {
    for (let j = 0; j < matrix[i].length; j++) {
      data.push([j, i, matrix[i][j]])
    }
  }
  
  const maxVal = Math.max(...matrix.flat())
  console.log('Max value in matrix:', maxVal)
  
  return {
    title: { text: '混淆矩阵', left: 'center' },
    tooltip: {
      position: 'top',
      formatter: (params) => {
        return `真实: ${labels[params.data[1]]}<br/>预测: ${labels[params.data[0]]}<br/>数量: ${params.data[2]}`
      }
    },
    grid: {
      height: '50%',
      top: '10%'
    },
    xAxis: {
      type: 'category',
      data: labels,
      splitArea: { show: true }
    },
    yAxis: {
      type: 'category',
      data: labels,
      splitArea: { show: true }
    },
    visualMap: {
      min: 0,
      max: maxVal,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: '15%'
    },
    series: [{
      name: '混淆矩阵',
      type: 'heatmap',
      data: data,
      label: {
        show: true
      },
      emphasis: {
        itemStyle: {
          shadowBlur: 10,
          shadowColor: 'rgba(0, 0, 0, 0.5)'
        }
      }
    }]
  }
})

const reportTableData = computed(() => {
  if (!metricsData.value?.classification_report) return []
  const report = metricsData.value.classification_report
  const data = []
  if (report['0']) {
    data.push({
      metric: '正向 (0)',
      precision: (report['0'].precision || 0).toFixed(4),
      recall: (report['0'].recall || 0).toFixed(4),
      f1: (report['0']['f1-score'] || 0).toFixed(4),
      support: report['0'].support || 0
    })
  }
  if (report['1']) {
    data.push({
      metric: '负向 (1)',
      precision: (report['1'].precision || 0).toFixed(4),
      recall: (report['1'].recall || 0).toFixed(4),
      f1: (report['1']['f1-score'] || 0).toFixed(4),
      support: report['1'].support || 0
    })
  }
  return data
})

const loadModels = async () => {
  loading.value = true
  try {
    const res = await modelsAPI.list()
    models.value = res.data.models || []
  } catch (err) {
    ElMessage.error('加载模型列表失败')
  } finally {
    loading.value = false
  }
}

const viewMetrics = async (modelId) => {
  try {
    chartReady.value = false
    const res = await modelsAPI.getMetrics(modelId)
    console.log('Metrics response:', res.data) // 调试日志
    metricsData.value = res.data
    console.log('Confusion matrix:', res.data.confusion_matrix) // 调试日志
    metricsVisible.value = true
    // 等待对话框打开后再初始化图表
    await nextTick()
    setTimeout(() => {
      chartReady.value = true
      chartKey.value++ // 强制重新渲染图表
    }, 100)
  } catch (err) {
    console.error('Failed to load metrics:', err)
    ElMessage.error('加载指标失败')
  }
}

const handleDialogOpened = () => {
  // 对话框完全打开后，确保图表容器已渲染
  chartReady.value = false
  nextTick(() => {
    setTimeout(() => {
      chartReady.value = true
      chartKey.value++ // 强制重新渲染图表
    }, 50)
  })
}

const useModel = (model) => {
  router.push({
    name: 'Predict',
    query: {
      framework: model.framework,
      arch: model.algorithm,
      model_path: model.artifacts?.model_path || ''
    }
  })
  ElMessage.success('已切换到预测页面')
}

const handleDelete = async (modelId) => {
  console.log('handleDelete called with modelId:', modelId)
  if (!modelId) {
    ElMessage.error('模型ID无效')
    return
  }
  try {
    const result = await ElMessageBox.confirm(
      '确定要删除这个模型吗？删除后将无法恢复。',
      '确认删除',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )
    console.log('User confirmed deletion, result:', result)
    console.log('Sending delete request for modelId:', modelId)
    const res = await modelsAPI.delete(modelId)
    console.log('Delete response:', res)
    ElMessage.success('模型已删除')
    await loadModels() // 重新加载列表
  } catch (err) {
    console.error('Delete error:', err)
    // ElMessageBox.confirm 取消时会抛出 'cancel' 字符串
    if (err === 'cancel' || err === 'close') {
      console.log('User cancelled deletion')
      return
    }
    const errorMsg = err.response?.data?.detail || err.message || '删除失败'
    ElMessage.error('删除失败: ' + errorMsg)
  }
}

onMounted(() => {
  loadModels()
})
</script>

<style scoped>
.models-page {
  max-width: 1200px;
  margin: 0 auto;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>

