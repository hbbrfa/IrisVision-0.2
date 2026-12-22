import Icon from './Icon.jsx'
import { LVL, STATUS } from '../constants.js'

export const LevelBadge = ({ level }) => !level ? <span className="small">—</span> : (
  <span className={'badge ' + { darurat: 'b-r', sedang: 'b-s', rendah: 'b-l' }[level]}>
    {level === 'darurat' && <Icon name="alert" />} {LVL[level].toUpperCase()}
  </span>)

export const StatusBadge = ({ status }) => (
  <span className={'badge ' + { draft: 'b-gy', menunggu_dokter: 'b-ye', selesai: 'b-gr' }[status]}>
    {status === 'selesai' && <Icon name="check" />} {STATUS[status]}
  </span>)
