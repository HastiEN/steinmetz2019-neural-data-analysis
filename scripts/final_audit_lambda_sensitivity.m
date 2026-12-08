function final_audit_lambda_sensitivity()
% Compare direct lambda=.5 fits with the author's automatic-path interpolation,
% conditional on the audited discovery bases and eligibility cohort.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit');
addpath(fullfile(root,'references','glmnet_matlab'));
lock=jsondecode(fileread(fullfile(root,'logs','final_audit','example_selection_locked.json')));
if iscell(lock.selected)
 sessions=cellfun(@(x)x.session,lock.selected,'UniformOutput',false)';
 ids=cellfun(@(x)x.cluster_id,lock.selected)';
else
 sessions={lock.selected.session};ids=[lock.selected.cluster_id];
end
sessions=[sessions {'Moniz_2017-05-15','Cori_2016-12-17','Radnitz_2017-01-12'}];ids=[ids 594 1097 1025];
load(fullfile(base,'rrr_bases.mat'),'Bfull');no=load(fullfile(base,'rrr_exclusion_bases.mat'));testb=load(fullfile(base,'rrr_residual_bases.mat'));
opts=glmnetSet(struct('alpha',.5));direct=glmnetSet(struct('alpha',.5,'lambda',.5));rows={};
for i=1:numel(ids)
 folder=fullfile(base,sessions{i});d=load(fullfile(folder,'kernel_bank.mat'));f=load(fullfile(folder,'rrr_full.mat'));
 j=find(d.cluster_ids==ids(i));if isempty(j);continue;end
 Y=double(d.Y(:,j));odd=logical(d.discovery(:));tid=d.trial_id(:);Z=full(d.A*Bfull);
 full_path=cvprefix(Z,Y,odd,tid,logical(d.eval_full(:)),f.uids,f.folds,50,5,opts);
 full_direct_check=cvprefix(Z,Y,odd,tid,logical(d.eval_full(:)),f.uids,f.folds,50,5,direct);
 fixed_full=f.full_score(j);assert(abs(max(full_direct_check)-fixed_full)<1e-8);
 r=load(fullfile(folder,'rrr_residual_Choice.mat'));nf=load(fullfile(folder,'rrr_nested_Choice.mat'));
 ix=find(nf.cluster_ids==ids(i));if isempty(ix);continue;end
 zno=full(d.A(:,no.keep_Choice+1)*no.Bno_Choice);
 fit=glmnet(zno(odd,:),Y(odd),'gaussian',opts);coef=full(glmnetCoef(fit,.5));R=Y-zno*coef(2:end);
 zc=full(d.A(:,testb.test_Choice+1)*testb.Btest_Choice);
 choice_path=cvprefix(zc,R,odd,tid,logical(d.eval_nested(:)),nf.uids,nf.folds,18,10,opts);
 choice_direct_check=cvprefix(zc,double(r.R(:,ix)),odd,tid,logical(d.eval_nested(:)),nf.uids,nf.folds,18,10,direct);
 assert(abs(max(choice_direct_check)-nf.nested_score(ix))<1e-8);
 row=struct('session',sessions{i},'cluster_id',ids(i),'full_direct_EV',fixed_full,'full_path_EV',max(full_path),...
   'Choice_direct_EV',nf.nested_score(ix),'Choice_path_EV',max(choice_path),'direct_cv_reconstruction_error',abs(max(full_direct_check)-fixed_full));
 rows{end+1}=row;
 fprintf('Lambda-path check %s %d: Choice direct %.5f, path %.5f\n',sessions{i},ids(i),row.Choice_direct_EV,row.Choice_path_EV);
end
writetable(struct2table(vertcat(rows{:})),fullfile(root,'figures','final_audit','lambda_path_sensitivity.csv'));
end
function scores=cvprefix(Z,Y,odd,tid,ev,uids,folds,nr,nfold,opts)
pred=zeros(numel(Y),nr);eval=odd&ev;
for k=1:nfold
 tr=odd&ismember(tid,uids(folds~=k));te=eval&ismember(tid,uids(folds==k));
 fit=glmnet(Z(tr,:),Y(tr),'gaussian',opts);coef=full(glmnetCoef(fit,.5));
 pred(te,:)=cumsum(Z(te,1:nr).*coef(2:nr+1)',2);
end
scores=1-var(Y(eval)-pred(eval,:),0,1)/var(Y(eval));
end
