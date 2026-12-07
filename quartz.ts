import { Graph } from "@quartz-community/graph"
import { RecentNotes } from "@quartz-community/recent-notes"
import ConditionalRender from "./quartz/components/ConditionalRender"
import { loadQuartzConfig, loadQuartzLayout } from "./quartz/plugins/loader/config-loader"

export default await loadQuartzConfig()

const standard = await loadQuartzLayout()
// Slugs start with the chapter number, then the lesson number within that chapter.
const lessonOrder = new Intl.Collator("en", { numeric: true })
const homeNotes = ConditionalRender({
  condition: ({ fileData }) => fileData.slug === "index",
  component: RecentNotes({
    title: "전체 글",
    limit: Infinity,
    hideFolderPages: true,
    hideTagPages: true,
    showTags: false,
    sort: (a, b) => lessonOrder.compare(a.slug ?? "", b.slug ?? ""),
  }),
})

const homeGraph = ConditionalRender({
  condition: ({ fileData }) => fileData.slug === "index",
  component: Graph({
    localGraph: {
      depth: -1,
      showTags: false,
      focusOnHover: true,
      enableRadial: true,
      linkDistance: 38,
      fontSize: 0.9,
      opacityScale: 2,
    },
  }),
})

export const layout = await loadQuartzLayout({
  byPageType: {
    content: {
      beforeBody: [...(standard.defaults.beforeBody ?? []), homeGraph],
      afterBody: [homeNotes, ...(standard.defaults.afterBody ?? [])],
    },
  },
})
